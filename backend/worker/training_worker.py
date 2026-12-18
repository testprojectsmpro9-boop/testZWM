"""
Training worker for ZWM project.

Usage:
    # Run once (process a single queued job and exit):
    python worker/training_worker.py --once

    # Run continuously (poll every N seconds):
    python worker/training_worker.py

Notes:
- Uses the project's SQLAlchemy SessionLocal and TrainingJob/ModelVersion models.
- Prepares a local YOLO dataset under worker/datasets/{job_id} from training-eligible DB images only
- Calls ultralytics.YOLO.train(...) to start training (this requires ultralytics installed and GPU for reasonable speed).
- After training completes, takes THIS run's best.pt (trainer save_dir) and copies it to backend/models/{version}_{job_id}_best.pt
- Updates TrainingJob and creates a ModelVersion row; activation goes through the A4 deployment engine (lock, staging, audit).

This worker is intentionally simple for development use.
"""
from __future__ import annotations
import argparse
import json
import logging
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple, Dict, List

from sqlalchemy.exc import SQLAlchemyError

from app.config import settings
from app.database import SessionLocal
from app.models.training import TrainingJob, ModelVersion
from app.models.image import Image
from app.models.category import Category

logger = logging.getLogger("training_worker")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# Where to place trained models locally (development)
MODELS_DIR = Path(settings.YOLO_MODEL_PATH).resolve().parent
RUNS_ROOT = Path.cwd() / "runs"
WORKER_ROOT = Path(__file__).resolve().parent
DATASETS_ROOT = WORKER_ROOT / "datasets"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def claim_queued_job(db) -> Optional[TrainingJob]:
    """Claim a single queued job atomically. Returns the TrainingJob or None."""
    try:
        # Try optimistic locking (Postgres): SELECT ... FOR UPDATE SKIP LOCKED
        # Snapshot (automatic) jobs are handled only by the Celery snapshot path.
        q = db.query(TrainingJob).filter(TrainingJob.status == "queued", TrainingJob.snapshot_id.is_(None))
        job = q.with_for_update(skip_locked=True).first()
    except Exception:
        # Fallback: simple select
        job = db.query(TrainingJob).filter(
            TrainingJob.status == "queued", TrainingJob.snapshot_id.is_(None)
        ).first()

    if not job:
        return None

    # Mark as running and set started_at
    job.status = "running"
    job.started_at = datetime.now(timezone.utc)
    db.add(job)
    db.commit()
    db.refresh(job)
    logger.info("Claimed job %s -> running", job.job_id)
    return job


class DatasetNotReadyError(RuntimeError):
    """No usable, governed training data: training must not start."""


def build_dataset_from_permanent(dest_dir: Path) -> Tuple[Path, int, List[str]]:
    """
    Build the legacy YOLO dataset under dest_dir from the DATABASE's training-eligible
    images only (images.training_sequence set = governed, finalized labels).

    Fail-closed (fresh-start hardening, incorporated from code_fix.patch 2026-11-14 in
    ZWM-TRAINING-READY-01):
      * never scans upload folders, so files without a live image row (stale datasets,
        test residue, archived cycles) can never be trained on;
      * never fabricates labels or a synthetic sample image (the former fallbacks wrote
        "0 0.5 0.5 0.8 0.8" labels for un-annotated uploads and a generated green square);
      * raises DatasetNotReadyError when there is nothing eligible or when an eligible
        image's image/label file is missing.
    Returns (data_yaml_path, nc, names).
    """
    from app.services.training_dataset_service import eligible_images_query

    images = []  # list of (img_path, txt_path)
    missing = []
    db = SessionLocal()
    try:
        for img in eligible_images_query(db).order_by(Image.training_sequence).all():
            src_img = Path(img.permanent_s3_path) if img.permanent_s3_path else None
            src_txt = Path(img.yolo_txt_path) if img.yolo_txt_path else None
            if not (src_img and src_img.is_file() and src_txt and src_txt.is_file()):
                missing.append(img.image_id)
                continue
            images.append((src_img, src_txt))
    finally:
        db.close()

    if missing:
        raise DatasetNotReadyError(
            f"{len(missing)} training-eligible image(s) have a missing image or label file; "
            f"refusing to train on a partial dataset (first: {missing[0]})")
    if not images:
        raise DatasetNotReadyError("no training-eligible images: nothing to train on")

    # Read categories and build names list
    db = SessionLocal()
    try:
        # names[i] must match YOLO class index i written in label TXT files.
        from app.services.training_dataset_service import ensure_yolo_class_indices
        ensure_yolo_class_indices(db)
        cats = db.query(Category).order_by(Category.yolo_class_index).all()
        names = [c.class_name for c in cats]
        nc = len(names)
    finally:
        db.close()

    # Create train/val split (80/20)
    images.sort()  # deterministic
    split = int(len(images) * 0.8)
    train = images[:split]
    val = images[split:]

    # Create destination structure
    imgs_train = dest_dir / "images" / "train"
    imgs_val = dest_dir / "images" / "val"
    labels_train = dest_dir / "labels" / "train"
    labels_val = dest_dir / "labels" / "val"
    for p in (imgs_train, imgs_val, labels_train, labels_val):
        p.mkdir(parents=True, exist_ok=True)

    def copy_set(items, imgs_dest, labels_dest):
        for img_path, txt_path in items:
            dst_img = imgs_dest / img_path.name
            dst_txt = labels_dest / txt_path.name
            shutil.copy2(img_path, dst_img)
            shutil.copy2(txt_path, dst_txt)

    copy_set(train, imgs_train, labels_train)
    copy_set(val, imgs_val, labels_val)

    # Write data.yaml
    data_yaml = dest_dir / "data.yaml"
    content = {
        "path": str(dest_dir),
        "train": "images/train",
        "val": "images/val",
        "nc": nc,
        "names": names,
    }
    with open(data_yaml, "w") as fh:
        json.dump(content, fh)

    return data_yaml, nc, names


def find_run_best_pt(save_dir: Optional[Path], run_name: str, not_before: float) -> Optional[Path]:
    """
    best.pt produced by THIS training run only: the trainer's own save_dir (fallback
    runs/detect/<run_name>), written after the run started. Never searches other runs,
    ~/runs or the working directory, so an older model's weights can never be returned.
    """
    candidates = []
    if save_dir is not None:
        candidates.append(Path(save_dir) / "weights" / "best.pt")
    candidates.append(RUNS_ROOT / "detect" / run_name / "weights" / "best.pt")
    for cand in candidates:
        try:
            if cand.is_file() and cand.stat().st_size > 0 and cand.stat().st_mtime >= not_before:
                return cand
        except OSError:
            continue
    logger.error("Training run %s produced no fresh best.pt (checked %s)", run_name,
                 ", ".join(str(c) for c in candidates))
    return None


class TrainingConfigError(ValueError):
    """The administrator training settings cannot be turned into a valid YOLO run."""


# Admin "YOLO Model Architecture" setting -> pretrained base weights.
ARCHITECTURE_WEIGHTS = {
    "YOLO8": "yolov8n.pt",
    "YOLOV8": "yolov8n.pt",
    "YOLOV8N": "yolov8n.pt",
    "YOLO11N": "yolo11n.pt",
    "YOLO11": "yolo11s.pt",
    "YOLO12": "yolo12n.pt",
}
DEVICE_SETTINGS = {"GPU (CUDA)": "cuda", "GPU": "cuda", "CUDA": "cuda", "CPU": "cpu"}
OPTIMIZERS = {"SGD", "Adam", "AdamW", "NAdam", "RAdam", "RMSProp", "auto"}


def resolve_training_config(db=None) -> Dict:
    """
    Turn the administrator's ML pipeline settings (system_settings row 1) into
    explicit Ultralytics training arguments. Fails closed: an unknown architecture,
    an invalid number or a GPU request on a machine without CUDA raises
    TrainingConfigError -- there is no silent fallback to other weights or devices.
    """
    from app.models.setting import SystemSetting

    own = db is None
    db = db or SessionLocal()
    try:
        row = db.query(SystemSetting).filter(SystemSetting.id == 1).first()
        col = SystemSetting.__table__.c

        def value(name):
            v = getattr(row, name, None) if row is not None else None
            return v if v is not None else col[name].default.arg
        arch, epochs, image_size = value("active_model"), value("epochs"), value("image_size")
        batch, device_label, optimizer, lr0 = value("batch_size"), value("device"), value("optimizer"), value("learning_rate")
    finally:
        if own:
            db.close()

    key = str(arch or "").strip().upper().replace(" ", "")
    if key not in ARCHITECTURE_WEIGHTS:
        raise TrainingConfigError(f"unsupported model architecture setting {arch!r}; "
                                  f"supported: {sorted(set(ARCHITECTURE_WEIGHTS))}")
    weights_name = ARCHITECTURE_WEIGHTS[key]
    local = Path(settings.TRAINING_BASE_WEIGHTS_DIR) / weights_name
    base_weights = str(local) if local.is_file() else weights_name  # else: official download by name

    try:
        imgsz = int(str(image_size).replace("×", "x").lower().split("x")[0].strip())
    except (TypeError, ValueError):
        raise TrainingConfigError(f"invalid image size setting {image_size!r}")
    if not 32 <= imgsz <= 2048 or imgsz % 32:
        raise TrainingConfigError(f"image size {imgsz} must be a multiple of 32 between 32 and 2048")
    if not isinstance(epochs, int) or not 1 <= epochs <= 1000:
        raise TrainingConfigError(f"invalid epochs setting {epochs!r}")
    if not isinstance(batch, int) or not 1 <= batch <= 512:
        raise TrainingConfigError(f"invalid batch size setting {batch!r}")
    if optimizer not in OPTIMIZERS:
        raise TrainingConfigError(f"unsupported optimizer {optimizer!r}")
    try:
        lr0 = float(lr0)
    except (TypeError, ValueError):
        raise TrainingConfigError(f"invalid learning rate {lr0!r}")
    if not 0 < lr0 <= 1:
        raise TrainingConfigError(f"learning rate {lr0} out of range (0, 1]")

    kind = DEVICE_SETTINGS.get(str(device_label).strip())
    if kind is None:
        raise TrainingConfigError(f"unsupported device setting {device_label!r}")
    if kind == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise TrainingConfigError(
                "device setting is GPU (CUDA) but no CUDA device is available on this worker; "
                "set the training device to CPU or run the worker on a GPU host")
        device = "0"
    else:
        device = "cpu"

    return {
        "architecture": str(arch), "base_weights": base_weights, "epochs": epochs, "imgsz": imgsz,
        "batch": batch, "device": device, "device_setting": str(device_label),
        "optimizer": optimizer, "lr0": lr0,
    }


def _metrics_from(result) -> Dict:
    """Validation metrics of the finished run, as Ultralytics reported them (no invention)."""
    rd = getattr(result, "results_dict", None)
    if not isinstance(rd, dict):
        return {}
    pick = {"precision": "metrics/precision(B)", "recall": "metrics/recall(B)",
            "map50": "metrics/mAP50(B)", "map50_95": "metrics/mAP50-95(B)", "fitness": "fitness"}
    out = {k: float(rd[v]) for k, v in pick.items() if rd.get(v) is not None}
    out["source"] = "ultralytics_final_validation_on_val_split"
    return out


def run_ultralytics_training(data_yaml: Path, run_name: str, config: Optional[Dict] = None) -> Tuple[Optional[Path], Dict]:
    """
    Real Ultralytics YOLO training with the administrator's settings.
    Returns (best_pt_path_of_THIS_run, metrics). The run writes into its own
    directory under TRAINING_RUNS_DIR; the weights path comes from this run's
    trainer, so a best.pt of any other run can never be picked up.
    """
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        logger.exception("ultralytics not installed: %s", exc)
        raise

    config = config or resolve_training_config()
    project = Path(settings.TRAINING_RUNS_DIR)
    project.mkdir(parents=True, exist_ok=True)
    started = time.time() - 1.0          # filesystem mtime granularity
    logger.info("YOLO_TRAINING_START | run=%s | data=%s | config=%s", run_name, data_yaml, config)
    model = YOLO(config["base_weights"])
    result = model.train(
        data=str(data_yaml), epochs=config["epochs"], imgsz=config["imgsz"], batch=config["batch"],
        device=config["device"], optimizer=config["optimizer"], lr0=config["lr0"],
        project=str(project), name=run_name, exist_ok=False, workers=settings.TRAINING_DATALOADER_WORKERS,
        plots=False, verbose=False,
    )
    trainer = getattr(model, "trainer", None)
    save_dir = getattr(trainer, "save_dir", None)
    best = find_run_best_pt(Path(save_dir) if save_dir else None, run_name, started)
    if best is None:
        return None, {}
    metrics = _metrics_from(result)
    metrics["training_config"] = config
    metrics["run_dir"] = str(save_dir)
    metrics["epochs_completed"] = int(getattr(trainer, "epoch", -1)) + 1
    logger.info("YOLO_TRAINING_DONE | run=%s | best=%s | metrics=%s", run_name, best, metrics)
    return best, metrics


def process_job_once() -> bool:
    """Process a single queued job. Returns True if a job was processed."""
    db = SessionLocal()
    try:
        job = claim_queued_job(db)
        if not job:
            logger.info("No queued job found")
            return False

        job_id = job.job_id
        run_name = f"train_{job.version}_{job_id[:8]}"
        dataset_dir = DATASETS_ROOT / job_id
        if dataset_dir.exists():
            shutil.rmtree(dataset_dir, ignore_errors=True)
        dataset_dir.mkdir(parents=True, exist_ok=True)

        try:
            # Prepare dataset
            try:
                data_yaml, nc, names = build_dataset_from_permanent(dataset_dir)
            except Exception as exc:
                logger.exception("Dataset preparation failed: %s", exc)
                job.status = "failed"
                job.completed_at = datetime.now(timezone.utc)
                db.add(job)
                db.commit()
                return True

            # Run training
            try:
                best_pt, metrics = run_ultralytics_training(data_yaml, run_name)
            except Exception as exc:
                logger.exception("Training failed for job %s: %s", job_id, exc)
                job.status = "failed"
                job.completed_at = datetime.now(timezone.utc)
                db.add(job)
                db.commit()
                return True

            if not best_pt or not best_pt.exists():
                logger.error("Training finished but no best.pt found for job %s", job_id)
                job.status = "failed"
                job.completed_at = datetime.now(timezone.utc)
                db.add(job)
                db.commit()
                return True

            # Copy best.pt into models directory with a deterministic name
            dest_name = f"{job.version}_{job_id[:8]}_best.pt"
            dest_path = MODELS_DIR / dest_name
            try:
                shutil.copy2(best_pt, dest_path)
            except Exception as exc:
                logger.exception("Failed to copy best.pt to models dir: %s", exc)
                job.status = "failed"
                job.completed_at = datetime.now(timezone.utc)
                db.add(job)
                db.commit()
                return True

            # Register the model (inactive); activation goes through the A4 deployment
            # engine after the commit, never by writing YOLO_MODEL_PATH here (A4.1).
            try:
                new_model = ModelVersion(
                    job_id=job.job_id,
                    version=job.version,
                    is_current=False,
                    map_score=(metrics.get('map50') if isinstance(metrics, dict) else None),
                )
                db.add(new_model)

                # Save metadata (metrics, run info) alongside the model
                try:
                    metadata = {
                        "job_id": job.job_id,
                        "version": job.version,
                        "run_name": run_name,
                        "metrics": metrics,
                        "data_yaml": str(data_yaml),
                    }
                    metadata_path = MODELS_DIR / f"{job.version}_{job_id[:8]}_metadata.json"
                    with open(metadata_path, 'w') as mh:
                        json.dump(metadata, mh)
                    job.metadata_path = str(metadata_path)
                except Exception as meta_exc:
                    logger.exception("Failed to write metadata for job %s: %s", job_id, meta_exc)

                job.best_model_path = str(dest_path)
                job.status = "completed"
                job.completed_at = datetime.now(timezone.utc)

                db.add(job)
                db.commit()
                db.refresh(new_model)
                logger.info("Job %s completed successfully; model saved to %s", job_id, dest_path)
                from app.services.model_deployment_service import activate_after_legacy_training
                logger.info("Job %s model activation: %s", job_id,
                            activate_after_legacy_training(db, new_model.model_id))
            except SQLAlchemyError as exc:
                db.rollback()
                logger.exception("DB update failed for job %s: %s", job_id, exc)
                job.status = "failed"
                job.completed_at = datetime.now(timezone.utc)
                db.add(job)
                db.commit()

            return True
        finally:
            if dataset_dir.exists():
                shutil.rmtree(dataset_dir, ignore_errors=True)
            if DATASETS_ROOT.exists() and not any(DATASETS_ROOT.iterdir()):
                try:
                    DATASETS_ROOT.rmdir()
                except Exception:
                    pass

        return True
    finally:
        db.close()


def run_loop(poll_interval: int = 30):
    logger.warning("DEPRECATION WARNING: Continuous DB polling via training_worker.py is deprecated in favor of Celery. Running for legacy support.")
    logger.info("Starting training worker loop (poll_interval=%s seconds)", poll_interval)
    try:
        while True:
            processed = process_job_once()
            if not processed:
                time.sleep(poll_interval)
    except KeyboardInterrupt:
        logger.info("Training worker interrupted by user")


if __name__ == '__main__':
    logger.warning("DEPRECATION WARNING: Running training_worker.py direct execution is deprecated in favor of Celery.")
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true', help='Process only a single queued job and exit')
    parser.add_argument('--poll', type=int, default=30, help='Poll interval in seconds for loop mode')
    args = parser.parse_args()

    if args.once:
        process_job_once()
    else:
        run_loop(args.poll)
