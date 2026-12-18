"""
ZWM-TRAINING-READY-01 -- end-to-end training readiness corrections.

Covers:
  * threshold-10 cumulative milestones (9 -> none, 10 -> V1, 19 -> none, 20 -> V2 with all 20),
    snapshot immutability and split inheritance (no train/test leakage);
  * concurrent finalizations create exactly one job per milestone;
  * POST /api/ml/train goes through the snapshot pipeline only (no legacy/synthetic path);
  * explicit retry of failed snapshot jobs with monotonic attempt numbers;
  * admin training settings -> exact Ultralytics arguments; weights of THIS run only;
  * invalid settings / missing CUDA fail the job without automatic retries;
  * the legacy dataset builder never fabricates labels or images;
  * rejected uploads cannot be labeled into the training set;
  * first-training cycle works with NO model deployed (pending_admin_review upload).

Real YOLO training stays blocked by conftest; the Ultralytics class is replaced by a
recording fake where the wrapper's argument handling is under test.
"""
import threading
from pathlib import Path

import pytest

from app.config import settings
from app.models.image import Image
from app.models.setting import SystemSetting
from app.models.training import TrainingJob, TrainingJobEvent, TrainingSnapshotImage
from app.services import training_dataset_service as tds
from app.services import training_pipeline_service as tps
from worker.training_worker import run_ultralytics_training as _REAL_RUN_ULTRALYTICS_TRAINING
from test_training_foundation import (  # noqa: F401  (fixtures)
    Session, api, db, engine, queued, three_cats, user,
    _category, _complete_image, _complete_many, _set_threshold, _snapshot_ids, _snapshots,
    _uploaded_image, _annotate,
)


@pytest.fixture(autouse=True)
def _no_real_training(monkeypatch):
    from app.tasks import training_tasks
    from worker import training_worker

    def boom(*a, **k):
        raise AssertionError("real YOLO training must never run here")

    monkeypatch.setattr(training_tasks, "run_ultralytics_training", boom)
    monkeypatch.setattr(training_worker, "run_ultralytics_training", boom)


def _jobs(db):
    db.expire_all()
    return db.query(TrainingJob).order_by(TrainingJob.created_at).all()


def _splits(db, snap):
    db.expire_all()
    return {m.image_id: m.split_type for m in db.query(TrainingSnapshotImage)
            .filter(TrainingSnapshotImage.snapshot_id == snap.snapshot_id).all()}


# ---------------------------------------------------------------------------
# 1. Threshold-10 cumulative milestones
# ---------------------------------------------------------------------------

class TestThresholdTenCumulative:
    def test_9_10_19_20_sequence(self, db, user, tmp_path, three_cats, queued):
        a, b, c = three_cats
        _set_threshold(db, 10)

        _complete_many(db, user, [(a, 4), (b, 3), (c, 2)], tmp_path)      # 9
        assert _snapshots(db) == [] and _jobs(db) == []

        tenth = _complete_image(db, user, a, tmp_path)                     # 10
        [v1] = _snapshots(db)
        [job1] = _jobs(db)
        assert (v1.version, v1.milestone_count, v1.dataset_size, v1.threshold) == (1, 10, 10, 10)
        assert (job1.snapshot_id, job1.trigger, job1.status) == (v1.snapshot_id, "auto", "queued")
        v1_ids = _snapshot_ids(db, v1)
        assert tenth.image_id in v1_ids and len(v1_ids) == 10
        v1_splits = _splits(db, v1)
        assert sorted(v1_splits.values()).count("val") == 1 and sorted(v1_splits.values()).count("test") == 1

        # Images arriving after V1 (11..19) do not change V1 and create no job.
        _complete_many(db, user, [(b, 5), (c, 4)], tmp_path)              # 19
        assert len(_snapshots(db)) == 1 and len(_jobs(db)) == 1
        assert _snapshot_ids(db, v1) == v1_ids and _splits(db, v1) == v1_splits

        _complete_image(db, user, c, tmp_path)                             # 20
        v1_again, v2 = _snapshots(db)
        assert (v2.version, v2.milestone_count, v2.dataset_size) == (2, 20, 20)
        jobs = _jobs(db)
        assert len(jobs) == 2 and jobs[1].snapshot_id == v2.snapshot_id
        v2_ids = _snapshot_ids(db, v2)
        assert set(v1_ids) < set(v2_ids) and len(set(v2_ids)) == 20     # all 20, not only newest 10
        v2_splits = _splits(db, v2)
        # No leakage: every V1 image keeps its V1 split in V2.
        assert all(v2_splits[i] == s for i, s in v1_splits.items())
        assert Counter_(v2_splits.values()) == {"train": 16, "val": 2, "test": 2}
        # Exactly one job per snapshot, even after repeated sweeps/reconciles.
        tds.reconcile_training_snapshots(db)
        tps.dispatch_pending_training_jobs(db)
        tps.dispatch_pending_training_jobs(db)
        assert len(_jobs(db)) == 2 and sorted(queued) == sorted(j.job_id for j in _jobs(db))

    def test_concurrent_finalizations_create_one_job(self, db, Session, user, tmp_path, three_cats, monkeypatch):
        a, _, _ = three_cats
        _set_threshold(db, 10)
        real = tds.create_next_snapshot_if_ready
        monkeypatch.setattr(tds, "create_next_snapshot_if_ready", lambda _db: None)
        _complete_many(db, user, [(a, 10)], tmp_path)
        monkeypatch.setattr(tds, "create_next_snapshot_if_ready", real)

        barrier, errors = threading.Barrier(6), []

        def go():
            s = Session()
            try:
                barrier.wait()
                tds.reconcile_training_snapshots(s)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)
            finally:
                s.close()

        threads = [threading.Thread(target=go) for _ in range(6)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert errors == []
        assert len(_snapshots(db)) == 1 and len(_jobs(db)) == 1


def Counter_(values):
    from collections import Counter
    return dict(Counter(values))


# ---------------------------------------------------------------------------
# 2. Admin "Train" endpoint uses the snapshot pipeline only
# ---------------------------------------------------------------------------

class TestAdminTrainEndpoint:
    def test_not_ready_is_400_and_creates_nothing(self, db, user, tmp_path, three_cats, api, queued):
        a, _, _ = three_cats
        _set_threshold(db, 10)
        _complete_many(db, user, [(a, 3)], tmp_path)
        r = api.post("/api/ml/train")
        assert r.status_code == 400, r.text
        assert "next milestone at 10" in r.text
        assert _jobs(db) == [] and queued == []

    def test_toggle_off_snapshot_gets_job_via_train_button(self, db, user, tmp_path, three_cats, api, queued):
        a, _, _ = three_cats
        _set_threshold(db, 10)
        s = db.query(SystemSetting).filter(SystemSetting.id == 1).one()
        s.auto_train_toggle = False
        db.commit()
        _complete_many(db, user, [(a, 10)], tmp_path)
        [snap] = _snapshots(db)
        assert _jobs(db) == []

        r = api.post("/api/ml/train")
        assert r.status_code == 201, r.text
        body = r.json()
        [job] = _jobs(db)
        assert body["job_id"] == job.job_id and job.snapshot_id == snap.snapshot_id
        assert job.trigger == "admin_snapshot" and queued == [job.job_id]
        # Second press: nothing new to train.
        assert api.post("/api/ml/train").status_code == 400
        assert len(_jobs(db)) == 1

    def test_never_creates_legacy_job(self, db, user, tmp_path, three_cats, api, queued):
        a, _, _ = three_cats
        _set_threshold(db, 10)
        _complete_many(db, user, [(a, 10)], tmp_path)          # auto job already exists
        api.post("/api/ml/train")
        assert all(j.snapshot_id is not None for j in _jobs(db))


# ---------------------------------------------------------------------------
# 3. Retry of failed snapshot jobs
# ---------------------------------------------------------------------------

class TestFailedJobRetry:
    def _failed_job(self, db, user, tmp_path, three_cats, Session, monkeypatch):
        a, _, _ = three_cats
        _set_threshold(db, 10)
        _complete_many(db, user, [(a, 10)], tmp_path)
        [job] = _jobs(db)
        monkeypatch.setattr(settings, "TRAINING_MAX_ATTEMPTS", 1)

        def crash(data_yaml, run_name):
            raise RuntimeError("simulated trainer crash")

        out = tps.run_snapshot_job(job.job_id, session_factory=Session, train_fn=crash, heartbeat_interval=60)
        assert "retries exhausted" in out
        [job] = _jobs(db)
        assert job.status == "failed" and job.attempt_count == 1
        return job

    def test_retry_requeues_and_next_attempt_succeeds(self, db, user, tmp_path, three_cats, Session, monkeypatch, api):
        job = self._failed_job(db, user, tmp_path, three_cats, Session, monkeypatch)
        r = api.post(f"/api/ml/jobs/{job.job_id}/retry")
        assert r.status_code == 200, r.text
        [job] = _jobs(db)
        assert job.status == "queued" and job.attempt_count == 1
        assert tps.attempt_limit(db, job.job_id) == 2
        events = [e.event_type for e in db.query(TrainingJobEvent).filter(TrainingJobEvent.job_id == job.job_id)]
        assert "admin_retry" in events

        def ok(data_yaml, run_name):
            best = tmp_path / "retry_best.pt"
            best.write_bytes(b"W")
            return best, {"map50": 0.5}

        out = tps.run_snapshot_job(job.job_id, session_factory=Session, train_fn=ok, heartbeat_interval=60)
        assert "completed" in out
        [job] = _jobs(db)
        assert job.status == "completed" and job.attempt_count == 2       # monotonic fencing token
        assert Path(job.best_model_path).name.endswith("_a2_best.pt")

    def test_retry_refuses_non_failed(self, db, user, tmp_path, three_cats, api):
        a, _, _ = three_cats
        _set_threshold(db, 10)
        _complete_many(db, user, [(a, 10)], tmp_path)
        [job] = _jobs(db)
        assert api.post(f"/api/ml/jobs/{job.job_id}/retry").status_code == 409
        assert api.post("/api/ml/jobs/does-not-exist/retry").status_code == 404

    def test_config_error_fails_without_burning_retries(self, db, user, tmp_path, three_cats, Session):
        from worker.training_worker import TrainingConfigError
        a, _, _ = three_cats
        _set_threshold(db, 10)
        _complete_many(db, user, [(a, 10)], tmp_path)
        [job] = _jobs(db)

        def bad(data_yaml, run_name):
            raise TrainingConfigError("device setting is GPU (CUDA) but no CUDA device is available")

        out = tps.run_snapshot_job(job.job_id, session_factory=Session, train_fn=bad, heartbeat_interval=60)
        assert "configuration invalid" in out
        [job] = _jobs(db)
        assert job.status == "failed" and job.attempt_count == 1 and "CUDA" in job.error_message


# ---------------------------------------------------------------------------
# 4. Training configuration and the real-training wrapper
# ---------------------------------------------------------------------------

class _FakeTrainer:
    def __init__(self, save_dir):
        self.save_dir = save_dir
        self.best = save_dir / "weights" / "best.pt"
        self.epoch = 2


class _FakeYOLO:
    calls = []

    def __init__(self, weights):
        self.weights = weights
        self.trainer = None

    def train(self, **kw):
        _FakeYOLO.calls.append((self.weights, kw))
        save_dir = Path(kw["project"]) / kw["name"]
        (save_dir / "weights").mkdir(parents=True)
        (save_dir / "weights" / "best.pt").write_bytes(b"THIS-RUN")
        self.trainer = _FakeTrainer(save_dir)

        class R:
            results_dict = {"metrics/precision(B)": 0.5, "metrics/recall(B)": 0.4,
                            "metrics/mAP50(B)": 0.3, "metrics/mAP50-95(B)": 0.2, "fitness": 0.21}
        return R()


class TestTrainingConfig:
    def _set(self, db, **values):
        s = db.query(SystemSetting).filter(SystemSetting.id == 1).one()
        for k, v in values.items():
            setattr(s, k, v)
        db.commit()

    def test_settings_map_to_explicit_arguments(self, db):
        from worker.training_worker import resolve_training_config
        self._set(db, active_model="YOLO8", epochs=7, image_size="416 × 416", batch_size=4,
                  device="CPU", optimizer="SGD", learning_rate=0.005)
        cfg = resolve_training_config(db)
        assert cfg["base_weights"].endswith("yolov8n.pt")
        assert (cfg["epochs"], cfg["imgsz"], cfg["batch"], cfg["device"], cfg["optimizer"], cfg["lr0"]) == \
            (7, 416, 4, "cpu", "SGD", 0.005)

    def test_gpu_without_cuda_fails_closed(self, db, monkeypatch):
        import torch
        from worker.training_worker import TrainingConfigError, resolve_training_config
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        self._set(db, device="GPU (CUDA)", active_model="YOLO8")
        with pytest.raises(TrainingConfigError, match="no CUDA device"):
            resolve_training_config(db)

    @pytest.mark.parametrize("field,value", [("active_model", "YOLO99"), ("image_size", "500 × 500"),
                                             ("epochs", 0), ("optimizer", "Magic")])
    def test_invalid_settings_rejected(self, db, field, value):
        from worker.training_worker import TrainingConfigError, resolve_training_config
        self._set(db, **{"device": "CPU", "active_model": "YOLO8", field: value})
        with pytest.raises(TrainingConfigError):
            resolve_training_config(db)

    def test_wrapper_uses_settings_and_this_runs_weights_only(self, monkeypatch, tmp_path):
        import ultralytics
        real_fn = _REAL_RUN_ULTRALYTICS_TRAINING        # captured before the autouse fixture
        monkeypatch.setattr(ultralytics, "YOLO", _FakeYOLO)
        monkeypatch.setattr(settings, "TRAINING_RUNS_DIR", str(tmp_path / "runs"))
        # A newer, unrelated best.pt elsewhere must never be picked up.
        stale = tmp_path / "runs" / "detect" / "other" / "weights"
        stale.mkdir(parents=True)
        (stale / "best.pt").write_bytes(b"STALE")
        _FakeYOLO.calls.clear()
        cfg = {"architecture": "YOLO8", "base_weights": "yolov8n.pt", "epochs": 3, "imgsz": 320, "batch": 2,
               "device": "cpu", "device_setting": "CPU", "optimizer": "AdamW", "lr0": 0.01}
        best, metrics = real_fn(tmp_path / "data.yaml", "run_x", config=cfg)
        (stale / "best.pt").write_bytes(b"STALE-NEWER")
        assert best.read_bytes() == b"THIS-RUN" and best.parent.parent.name == "run_x"
        [(weights, kw)] = _FakeYOLO.calls
        assert weights == "yolov8n.pt"
        assert (kw["epochs"], kw["imgsz"], kw["batch"], kw["device"], kw["optimizer"], kw["lr0"]) == \
            (3, 320, 2, "cpu", "AdamW", 0.01)
        assert kw["exist_ok"] is False and Path(kw["project"]) == tmp_path / "runs"
        assert metrics["map50"] == 0.3 and metrics["precision"] == 0.5 and metrics["training_config"] == cfg


# ---------------------------------------------------------------------------
# 5. Legacy dataset builder never fabricates data
# ---------------------------------------------------------------------------

def test_legacy_builder_refuses_without_real_labels(monkeypatch, tmp_path):
    """DB-driven builder: unlabelled uploads on disk are never used, nothing is fabricated."""
    from worker import training_worker
    from app.services import training_dataset_service as tds_mod
    uploads = tmp_path / "uploads"
    tmp_img_dir = uploads / "temporary" / "u1"
    tmp_img_dir.mkdir(parents=True)
    (tmp_img_dir / "x.jpg").write_bytes(b"not-labelled")
    stray = uploads / "dataset" / "plastic" / "images"
    stray.mkdir(parents=True)
    (stray / "old_cycle.jpg").write_bytes(b"old")
    monkeypatch.setattr(settings, "UPLOAD_FOLDER", str(uploads))
    original = tds_mod.eligible_images_query
    monkeypatch.setattr(tds_mod, "eligible_images_query", lambda db: original(db).filter(Image.image_id.in_([])))
    with pytest.raises(training_worker.DatasetNotReadyError):
        training_worker.build_dataset_from_permanent(tmp_path / "out")
    assert not (tmp_img_dir / "x.txt").exists()                               # no fabricated label
    assert not (uploads / "dataset" / "plastic" / "images" / "sample_waste_01.jpg").exists()
    assert not (tmp_path / "out" / "data.yaml").exists()


# ---------------------------------------------------------------------------
# 6. Rejected uploads and the first-training cycle without any model
# ---------------------------------------------------------------------------

class TestRejectedAndFirstCycle:
    def test_rejected_upload_cannot_be_labeled_or_finalized(self, db, user, tmp_path, three_cats, api):
        a, _, _ = three_cats
        img = _uploaded_image(db, user, a, tmp_path)
        img.status = "rejected"
        db.commit()
        r = api.post("/api/annotations", json={
            "image_id": img.image_id, "category_id": a.category_id, "annotation_type": "rectangle",
            "label_data": {"points": [{"x": 10, "y": 20}, {"x": 110, "y": 120}]},
            "image_width": 200, "image_height": 200})
        assert r.status_code == 409, r.text
        with pytest.raises(tds.LabelingFinalizationError, match="image_rejected"):
            tds.finalize_image_labeling(db, img.image_id)
        db.refresh(img)
        assert img.status == "rejected" and img.training_sequence is None

    def test_reject_of_permanent_image_refused_and_approve_keeps_permanent(self, db, user, tmp_path, three_cats, api):
        a, _, _ = three_cats
        _set_threshold(db, 100)
        img = _complete_image(db, user, a, tmp_path)
        assert img.status == "permanent"
        r = api.post(f"/api/admin/images/{img.image_id}/approve", json={"action": "reject"})
        assert r.status_code == 409
        r = api.post(f"/api/admin/images/{img.image_id}/approve", json={"action": "approve"})
        assert r.status_code == 200
        db.refresh(img)
        assert img.status == "permanent"

    def test_first_cycle_without_any_model(self, db, user, tmp_path, three_cats, api, monkeypatch, queued):
        """No model deployed: uploads land in pending_admin_review, yet a human-labeled image
        becomes training eligible and the 10th one creates V1 -- no circular dependency."""
        from app.services import model_cache
        monkeypatch.setattr(model_cache.YOLOModelCache, "get_model_with_identity", lambda self: (None, None))
        from app.services.image_validator import validate_ai_category_match
        a, _, _ = three_cats
        _set_threshold(db, 10)
        verdicts = []
        for i in range(10):
            img = _uploaded_image(db, user, a, tmp_path)
            v = validate_ai_category_match(img.temp_s3_path, a.class_name)
            verdicts.append(v["validation_result"])
            img.status, img.validation_result = v["status"], v["validation_result"]
            db.commit()
            assert img.status == "pending_admin_review"
            r = api.post("/api/annotations", json={
                "image_id": img.image_id, "category_id": a.category_id, "annotation_type": "rectangle",
                "label_data": {"points": [{"x": 10, "y": 20}, {"x": 110, "y": 120}]},
                "image_width": 200, "image_height": 200})
            assert r.status_code == 201, r.text
            r = api.post(f"/api/annotations/image/{img.image_id}/finalize")
            assert r.status_code == 200, r.text
            assert r.json()["training_eligible"] is True, r.json()
        assert set(verdicts) == {"MODEL_CLASS_NOT_SUPPORTED"}
        [v1] = _snapshots(db)
        assert v1.dataset_size == 10 and len(_jobs(db)) == 1
