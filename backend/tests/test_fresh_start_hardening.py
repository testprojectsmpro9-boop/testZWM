"""
Fresh-start hardening (pre-reset):
  1. manual training enforces readiness (no job below the milestone);
  2. the legacy dataset is built ONLY from DB training-eligible images -- no folder scan,
     no fabricated labels, no synthetic sample image;
  3. only THIS run's best.pt is used (no stale weights from other runs / ~/runs);
  4. immutable audit history of archived subjects is hidden from active-cycle views
     (predictions, deployment events, monitoring timeline) but readable by admins.
"""
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.config import settings
from app.models.image import Image
from app.models.prediction import PredictionRecord
from app.models.training import DeploymentEvent, TrainingJob, TrainingJobEvent
from worker import training_worker as tw


def _now():
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# 1. readiness enforcement
# ---------------------------------------------------------------------------

def test_manual_training_refused_when_not_ready(client, admin_auth, db, monkeypatch):
    from app.tasks.training_tasks import train_model
    queued = []
    monkeypatch.setattr(train_model, "delay", lambda job_id: queued.append(job_id))
    before = db.query(TrainingJob).count()
    r = client.post("/api/ml/train", headers=admin_auth["headers"])
    assert r.status_code == 400, r.text
    assert "not ready" in r.text
    db.expire_all()
    assert db.query(TrainingJob).count() == before          # no job row created
    assert queued == []                                       # nothing dispatched


# ---------------------------------------------------------------------------
# 2. DB-driven, fail-closed dataset builder
# ---------------------------------------------------------------------------

def _stray_files(root: Path):
    """Old-cycle residue that the previous folder scan would have trained on."""
    stray_img = root / "dataset" / "plastic" / "images" / "stale_old_cycle.jpg"
    stray_txt = root / "dataset" / "plastic" / "labels" / "stale_old_cycle.txt"
    tmp_img = root / "temporary" / "someone" / "unlabeled.jpg"
    for p in (stray_img, stray_txt, tmp_img):
        p.parent.mkdir(parents=True, exist_ok=True)
    stray_img.write_bytes(b"\xff\xd8\xff\xd9")
    stray_txt.write_text("0 0.5 0.5 0.2 0.2\n")
    tmp_img.write_bytes(b"\xff\xd8\xff\xd9")
    return stray_img, stray_txt, tmp_img


def _scope_eligible(monkeypatch, ids):
    """Use the REAL eligibility predicate, limited to this test's rows (other suites may leave eligible images)."""
    from app.services import training_dataset_service as tds
    original = tds.eligible_images_query
    monkeypatch.setattr(tds, "eligible_images_query", lambda db: original(db).filter(Image.image_id.in_(list(ids))))


def test_dataset_builder_refuses_without_eligible_images(db, tmp_path, monkeypatch):
    root = Path(settings.UPLOAD_FOLDER)
    stray_img, _, tmp_img = _stray_files(root)
    sample = root / "dataset" / "plastic" / "images" / "sample_waste_01.jpg"
    _scope_eligible(monkeypatch, [])          # no eligible images in scope; stray files exist on disk
    with pytest.raises(tw.DatasetNotReadyError):
        tw.build_dataset_from_permanent(tmp_path / "ds")
    assert not sample.exists()                               # no synthetic sample created
    assert not tmp_img.with_suffix(".txt").exists()          # no fabricated label written
    assert not (tmp_path / "ds" / "data.yaml").exists()


def _eligible_image(db, owner_id: str, root: Path, seq: int) -> str:
    image_id = str(uuid.uuid4())
    img = root / "dataset" / "plastic" / "images" / f"{image_id}.jpg"
    txt = root / "dataset" / "plastic" / "labels" / f"{image_id}.txt"
    img.parent.mkdir(parents=True, exist_ok=True)
    txt.parent.mkdir(parents=True, exist_ok=True)
    img.write_bytes(b"\xff\xd8\xff\xd9")
    txt.write_text("0 0.4 0.4 0.3 0.3\n")
    db.add(Image(image_id=image_id, user_id=owner_id, original_filename="x.jpg", status="permanent",
                 permanent_s3_path=str(img), yolo_txt_path=str(txt),
                 label_provenance="user_confirmed", label_sha256="a" * 64, label_fingerprint="b" * 64,
                 label_finalized_by=owner_id, label_finalized_at=_now(),
                 training_sequence=seq, training_eligible_at=_now()))
    db.commit()
    return image_id


def test_dataset_builder_uses_only_eligible_db_images(db, user_auth, tmp_path, monkeypatch):
    root = Path(settings.UPLOAD_FOLDER)
    stray_img, stray_txt, _ = _stray_files(root)
    ids = [_eligible_image(db, user_auth["user_id"], root, 900_000_001 + (uuid.uuid4().int % 90_000_000))
           for i in range(3)]
    # a NON-eligible permanent image with files must also be excluded
    plain = str(uuid.uuid4())
    p_img = root / "dataset" / "plastic" / "images" / f"{plain}.jpg"
    p_img.write_bytes(bytes([0xFF, 0xD8, 0xFF, 0xD9]))
    (root / "dataset" / "plastic" / "labels" / f"{plain}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    db.add(Image(image_id=plain, user_id=user_auth["user_id"], original_filename="p.jpg", status="permanent",
                 permanent_s3_path=str(p_img), yolo_txt_path=str(root / "dataset" / "plastic" / "labels" / f"{plain}.txt")))
    db.commit()
    _scope_eligible(monkeypatch, ids + [plain])
    try:
        data_yaml, nc, names = tw.build_dataset_from_permanent(tmp_path / "ds")
        copied = sorted(p.stem for p in (tmp_path / "ds" / "images").rglob("*.jpg"))
        assert copied == sorted(ids)                          # stray old-cycle file NOT included
        labels = sorted(p.stem for p in (tmp_path / "ds" / "labels").rglob("*.txt"))
        assert labels == sorted(ids)
        assert data_yaml.exists()
        # a missing label file of an eligible image fails closed (no partial dataset)
        os.remove(root / "dataset" / "plastic" / "labels" / f"{ids[0]}.txt")
        with pytest.raises(tw.DatasetNotReadyError):
            tw.build_dataset_from_permanent(tmp_path / "ds2")
    finally:
        # eligible images and their annotations are protected; clear eligibility, then remove
        db.query(Image).filter(Image.image_id.in_(ids)).update(
            {Image.training_sequence: None, Image.training_eligible_at: None}, synchronize_session=False)
        db.query(Image).filter(Image.image_id.in_(ids + [plain])).delete(synchronize_session=False)
        db.commit()


# ---------------------------------------------------------------------------
# 3. stale best.pt selection
# ---------------------------------------------------------------------------

def test_run_best_pt_ignores_other_and_stale_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(tw, "RUNS_ROOT", tmp_path / "runs")
    old = tmp_path / "runs" / "detect" / "train_v1_old" / "weights" / "best.pt"   # archived v1 run
    old.parent.mkdir(parents=True)
    old.write_bytes(b"old-weights")
    started = time.time()
    # this run produced nothing -> must NOT fall back to the old model
    assert tw.find_run_best_pt(None, "train_v1_new", started) is None
    # a same-named run directory left over from before this run started is stale
    stale = tmp_path / "runs" / "detect" / "train_v1_new" / "weights" / "best.pt"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"stale")
    os.utime(stale, (started - 3600, started - 3600))
    assert tw.find_run_best_pt(None, "train_v1_new", started) is None
    # fresh weights written by this run (trainer save_dir) are returned
    save_dir = tmp_path / "elsewhere" / "train_v1_new2"
    fresh = save_dir / "weights" / "best.pt"
    fresh.parent.mkdir(parents=True)
    fresh.write_bytes(b"fresh")
    assert tw.find_run_best_pt(save_dir, "train_v1_new2", started) == fresh


def test_run_ultralytics_training_returns_this_runs_weights(tmp_path, monkeypatch):
    """Fake ultralytics: train() writes best.pt into its own save_dir; an older best.pt elsewhere is ignored."""
    import sys
    import types
    monkeypatch.setattr(tw, "RUNS_ROOT", tmp_path / "runs")
    decoy = tmp_path / "runs" / "detect" / "train" / "weights" / "best.pt"
    decoy.parent.mkdir(parents=True)
    decoy.write_bytes(b"decoy")
    save_dir = tmp_path / "runs" / "detect" / "train_job"

    behaviour = {"write": True}

    class FakeYOLO:
        def __init__(self, name):
            self.trainer = None

        def train(self, **kw):
            if behaviour["write"]:
                (save_dir / "weights").mkdir(parents=True, exist_ok=True)
                (save_dir / "weights" / "best.pt").write_bytes(b"new")
            self.trainer = types.SimpleNamespace(save_dir=save_dir)
            return None

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO))
    cfg = {"architecture": "YOLO8", "base_weights": "yolov8n.pt", "epochs": 1, "imgsz": 64, "batch": 1,
           "device": "cpu", "device_setting": "CPU", "optimizer": "SGD", "lr0": 0.01}
    best, _ = tw.run_ultralytics_training(tmp_path / "data.yaml", "train_job", config=cfg)
    assert best == save_dir / "weights" / "best.pt"

    # Next run saves NO weights. Its own dir only holds the previous run's (old) file and the
    # newest best.pt on disk is an unrelated decoy: neither may be returned.
    old_t = time.time() - 3600
    os.utime(save_dir / "weights" / "best.pt", (old_t, old_t))
    os.utime(decoy, None)
    behaviour["write"] = False
    best2, _ = tw.run_ultralytics_training(tmp_path / "data.yaml", "train_job", config=cfg)
    assert best2 is None


# ---------------------------------------------------------------------------
# 4. active-cycle views vs immutable history
# ---------------------------------------------------------------------------

def _prediction(db, requested_by, image_id):
    rec = PredictionRecord(source="ai_polygon_click", status="succeeded", image_id=image_id,
                           requested_by=requested_by, environment="test", model_kind="segmentation_assistant",
                           attribution="base_weights", detection_count=0, detections=[],
                           confidence_is_model_score=False)
    db.add(rec)
    db.commit()
    return rec.prediction_id


def test_prediction_history_hidden_from_active_views(client, db, user_auth, admin_auth):
    uid = user_auth["user_id"]
    live_image = str(uuid.uuid4())
    db.add(Image(image_id=live_image, user_id=uid, original_filename="live.jpg", status="uploaded"))
    db.commit()
    live_pred = _prediction(db, uid, live_image)
    orphan_pred = _prediction(db, uid, str(uuid.uuid4()))        # image archived (deleted) earlier
    free_pred = _prediction(db, uid, None)                       # not image-related
    try:
        r = client.get("/api/ml/predictions?limit=200", headers=user_auth["headers"])
        ids = {i["prediction_id"] for i in r.json()["items"]}
        assert live_pred in ids and free_pred in ids and orphan_pred not in ids
        # users cannot request history; admins can
        assert client.get("/api/ml/predictions?include_history=true",
                          headers=user_auth["headers"]).status_code == 403
        r = client.get(f"/api/ml/predictions?user_id={uid}&include_history=true&limit=200",
                       headers=admin_auth["headers"])
        assert orphan_pred in {i["prediction_id"] for i in r.json()["items"]}
        # explicit lookup by id still works for the requester (audit access)
        assert client.get(f"/api/ml/predictions/{orphan_pred}", headers=user_auth["headers"]).status_code == 200
    finally:
        db.query(Image).filter(Image.image_id == live_image).delete(synchronize_session=False)
        db.commit()


def test_event_history_hidden_from_active_views(client, db, admin_auth):
    gone_job, gone_dep, gone_model = (str(uuid.uuid4()) for _ in range(3))
    db.add(TrainingJobEvent(event_id=str(uuid.uuid4()), job_id=gone_job, event_type="completed",
                            status_before="running", status_after="completed", created_at=_now()))
    db.add(DeploymentEvent(event_id=str(uuid.uuid4()), event_type="activation_succeeded",
                           model_id=gone_model, deployment_id=gone_dep, created_at=_now()))
    db.commit()
    live = TrainingJob(job_id=str(uuid.uuid4()), version="v_live", status="queued")
    db.add(live)                       # after_insert writes a live "created" event
    db.commit()
    try:
        ev = client.get("/api/ml/deployments/events", headers=admin_auth["headers"]).json()["events"]
        assert gone_dep not in {e.get("deployment_id") for e in ev}
        ev = client.get("/api/ml/deployments/events?include_history=true", headers=admin_auth["headers"]).json()["events"]
        assert gone_dep in {e.get("deployment_id") for e in ev}

        items = client.get("/api/ml/monitoring/timeline?limit=200", headers=admin_auth["headers"]).json()["items"]
        jobs = {i.get("job_id") for i in items if i["source"] == "training"}
        deps = {i.get("deployment_id") for i in items if i["source"] == "deployment"}
        assert live.job_id in jobs and gone_job not in jobs and gone_dep not in deps
        items = client.get("/api/ml/monitoring/timeline?limit=200&include_history=true",
                           headers=admin_auth["headers"]).json()["items"]
        assert gone_job in {i.get("job_id") for i in items}
    finally:
        db.query(TrainingJob).filter(TrainingJob.job_id == live.job_id).delete(synchronize_session=False)
        db.commit()
