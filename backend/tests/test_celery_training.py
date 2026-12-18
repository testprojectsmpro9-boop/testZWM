import uuid
import pytest
from unittest.mock import MagicMock
from sqlalchemy.exc import OperationalError
from celery.exceptions import MaxRetriesExceededError, Retry

from app.database import SessionLocal
from app.models.training import TrainingJob, ModelVersion
from app.models.category import Category
from app.tasks.training_tasks import train_model
from worker import training_worker
from test_training_worker import (  # noqa: F401
    setup_permanent_image, scope_dataset_to, release_eligibility, ensure_db_available, _model_state, _restore_model_state,
)


@pytest.fixture(autouse=True)
def isolated_legacy_training(monkeypatch, tmp_path):
    """
    Keep the legacy task away from real assets: model dir, active model path,
    uploads, datasets and runs all live under tmp_path.
    """
    import test_training_worker  # noqa: F401
    from app.config import settings
    from app.tasks import training_tasks

    active = tmp_path / "active" / "best.pt"
    active.parent.mkdir()
    active.write_bytes(b"ACTIVE")
    (tmp_path / "models").mkdir()
    monkeypatch.setattr(training_tasks, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(settings, "YOLO_MODEL_PATH", str(active))
    monkeypatch.setattr(settings, "DEPLOYED_MODELS_DIR", str(tmp_path / "deployed"))
    monkeypatch.setattr(settings, "UPLOAD_FOLDER", str(tmp_path / "uploads"))
    monkeypatch.setattr(training_worker, "RUNS_ROOT", tmp_path / "runs")
    # A5.1: test_training_worker resolves uploads from settings.UPLOAD_FOLDER (patched above)
    before = _model_state()
    yield active
    _restore_model_state(before)


def _patch_training(monkeypatch, fn):
    """Patch BOTH references: the task module imported the function by name."""
    from app.tasks import training_tasks
    monkeypatch.setattr(training_worker, 'run_ultralytics_training', fn)
    monkeypatch.setattr(training_tasks, 'run_ultralytics_training', fn)


def test_celery_task_success(monkeypatch, db, request):
    ensure_db_available()
    
    # Create category
    cat = Category(
        class_name=f'plastic_{uuid.uuid4().hex[:8]}',
        class_code=(uuid.uuid4().int % 1_000_000_000) + 1_000_000_000,
        validated_count=1,
    )
    db.add(cat)
    db.commit()
    
    # Create a governed, training-eligible permanent image
    img = setup_permanent_image(db, eligible=True)
    image_id = img.image_id
    request.addfinalizer(lambda: release_eligibility(db, image_id))
    scope_dataset_to(monkeypatch, image_id)
    
    # Create queued job
    job = TrainingJob(version='v1', status='queued')
    db.add(job)
    db.commit()
    
    # Mock YOLO training to create fake best.pt
    def fake_train(data_yaml, run_name, epochs=50, imgsz=640):
        run_dir = training_worker.RUNS_ROOT / 'detect' / run_name / 'weights'
        run_dir.mkdir(parents=True, exist_ok=True)
        best = run_dir / 'best.pt'
        best.write_bytes(b'BESTMODEL')
        return best, {'map50': 0.8}
        
    _patch_training(monkeypatch, fake_train)
    
    # Execute the Celery task synchronously
    result = train_model(job.job_id)
    assert "completed successfully" in result
    
    # Assert DB updates
    db.expire_all()
    j = db.query(TrainingJob).filter(TrainingJob.job_id == job.job_id).first()
    assert j.status == 'completed'
    assert j.best_model_path is not None
    assert j.metadata_path is not None
    
    mv = db.query(ModelVersion).filter(ModelVersion.job_id == job.job_id).first()
    assert mv is not None
    # ZWM-TRAINING-READY-01: finishing training never activates a model by default.
    assert mv.is_current is False
    assert "activation: registered (automatic activation disabled)" in result
    assert mv.map_score == 0.8


def test_celery_task_permanent_failure(monkeypatch, db):
    ensure_db_available()
    
    cat = Category(
        class_name=f'metal_{uuid.uuid4().hex[:8]}',
        class_code=(uuid.uuid4().int % 1_000_000_000) + 1_000_000_000,
        validated_count=1,
    )
    db.add(cat)
    db.commit()
    
    setup_permanent_image(db, user_id='user_fail')
    
    job = TrainingJob(version='v2', status='queued')
    db.add(job)
    db.commit()
    
    # Mock YOLO training to raise non-retryable exception
    def fake_train_fail(data_yaml, run_name, epochs=50, imgsz=640):
        raise ValueError("Invalid configuration for YOLO")
        
    _patch_training(monkeypatch, fake_train_fail)
    
    result = train_model(job.job_id)
    assert "failed" in result
    
    db.expire_all()
    j = db.query(TrainingJob).filter(TrainingJob.job_id == job.job_id).first()
    assert j.status == 'failed'
    assert j.metadata_path is not None


def test_celery_task_retry_transient_failure(monkeypatch, db):
    ensure_db_available()
    
    job = TrainingJob(version='v3', status='queued')
    db.add(job)
    db.commit()
    
    # Track calls
    retry_called = []
    
    # Mock task's retry method
    def fake_retry(self_task, exc, **kwargs):
        retry_called.append(exc)
        # Raise Retry exception to simulate Celery flow
        raise Retry("Simulated Celery Retry")
        
    monkeypatch.setattr(train_model, 'retry', fake_retry.__get__(train_model, type(train_model)))
    
    # Mock build_dataset_from_permanent to raise transient database OperationalError
    def fake_build_dataset_fail(dest_dir):
        raise OperationalError("SELECT 1", {}, "Database connection lost")
        
    monkeypatch.setattr('app.tasks.training_tasks.build_dataset_from_permanent', fake_build_dataset_fail)
    
    with pytest.raises(Retry):
        train_model(job.job_id)
        
    assert len(retry_called) == 1
    assert isinstance(retry_called[0], OperationalError)
    # The job is handed back to 'queued' so the retried delivery can claim it
    # (ZWM-TRAINING-READY-01: before, it stayed 'running' and every retry skipped it).
    db.expire_all()
    j = db.query(TrainingJob).filter(TrainingJob.job_id == job.job_id).first()
    assert j.status == 'queued'
    # Do not leave a queued legacy job behind for other tests' polling workers.
    j.status = 'failed'
    db.commit()


def test_celery_task_retry_exhausted(monkeypatch, db):
    ensure_db_available()
    
    job = TrainingJob(version='v4', status='queued')
    db.add(job)
    db.commit()
    
    # Mock retry to raise MaxRetriesExceededError
    def fake_retry_exhaust(self_task, exc, **kwargs):
        raise MaxRetriesExceededError("Simulated Max Retries Exceeded")
        
    monkeypatch.setattr(train_model, 'retry', fake_retry_exhaust.__get__(train_model, type(train_model)))
    
    def fake_build_dataset_fail(dest_dir):
        raise OperationalError("SELECT 1", {}, "Database connection lost")
        
    monkeypatch.setattr('app.tasks.training_tasks.build_dataset_from_permanent', fake_build_dataset_fail)
    
    with pytest.raises(MaxRetriesExceededError):
        train_model(job.job_id)
        
    db.expire_all()
    j = db.query(TrainingJob).filter(TrainingJob.job_id == job.job_id).first()
    assert j.status == 'failed'
    assert j.metadata_path is not None


def test_celery_task_duplicate_worker_skips(db):
    ensure_db_available()
    
    job = TrainingJob(version='v5', status='running')
    db.add(job)
    db.commit()
    
    result = train_model(job.job_id)
    assert "skipped" in result
    
    db.expire_all()
    j = db.query(TrainingJob).filter(TrainingJob.job_id == job.job_id).first()
    assert j.status == 'running'  # unchanged


def test_api_trigger_never_uses_legacy_path(client, admin_auth, monkeypatch):
    """
    ZWM-TRAINING-READY-01: POST /api/ml/train only trains locked snapshots. With no
    milestone reached it refuses (400); it never creates a legacy job, never calls the
    legacy Celery path directly and never starts an in-process training thread.
    """
    delay_called_with = []
    monkeypatch.setattr(train_model, 'delay', lambda job_id: delay_called_with.append(job_id))
    monkeypatch.setattr(
        'app.services.training_dataset_service.reconcile_training_snapshots', lambda db: [])
    before = SessionLocal().query(TrainingJob).filter(TrainingJob.snapshot_id.is_(None)).count()

    r = client.post("/api/ml/train", headers=admin_auth["headers"])

    assert r.status_code in (400, 201)
    assert delay_called_with == []
    session = SessionLocal()
    try:
        assert session.query(TrainingJob).filter(TrainingJob.snapshot_id.is_(None)).count() == before
    finally:
        session.close()
