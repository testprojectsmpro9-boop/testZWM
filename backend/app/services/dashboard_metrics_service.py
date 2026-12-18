"""
Dashboard labeling/training metrics (v1.1.0 Block A9).

Derived from persisted lifecycle state only; nothing here writes.

* Labeled      : the image's finalized label revision is current. Training-eligible
                 images (training_sequence set) are frozen and labeled by definition;
                 finalized-but-not-yet-eligible images (awaiting review) are checked
                 exactly like the A8 batch queue (label file SHA-256 + annotation
                 fingerprint), in bulk.
* Not labeled  : not labeled and still labelable (not expired_cleaned / rejected).
* Unavailable  : neither of the above (expired or rejected before a label was finalized).
* Trained      : DISTINCT images of training snapshots whose training job completed.
                 Snapshots are cumulative, so an image in V1 and V2 counts once; queued,
                 running or failed jobs never count.
"""
import hashlib
import json
from datetime import datetime, timezone
from typing import Iterable, Optional

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.models.annotation import Annotation
from app.models.image import Image
from app.models.training import TrainingJob, TrainingSnapshot, TrainingSnapshotImage
from app.models.upload_batch import UploadBatch, UploadBatchItem

UNAVAILABLE_STATUSES = ("expired_cleaned", "rejected")
JOB_COMPLETED = "completed"
_CHUNK = 1000


def _fingerprint(rows: Iterable[Annotation]) -> str:
    """Same canonical form as training_dataset_service.annotation_fingerprint (rows sorted by id)."""
    canon = [[a.annotation_id, a.category_id, a.annotation_type, a.label_data_json, bool(a.ai_generated),
              a.annotated_by] for a in rows]
    return hashlib.sha256(json.dumps(canon, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _chunks(seq, n=_CHUNK):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def _owner_filter(user_id: Optional[str]) -> list:
    return [Image.user_id == user_id] if user_id else []


def current_awaiting_review_ids(db: Session, user_id: Optional[str] = None) -> set:
    """Finalized, not yet training-eligible images whose finalized revision is still current."""
    from app.services.training_dataset_service import file_sha256

    candidates = (db.query(Image.image_id, Image.yolo_txt_path, Image.label_sha256, Image.label_fingerprint)
                  .filter(*_owner_filter(user_id), Image.training_sequence.is_(None),
                          Image.label_finalized_at.isnot(None), Image.label_sha256.isnot(None),
                          Image.label_fingerprint.isnot(None))
                  .all())
    if not candidates:
        return set()
    grouped = {}
    for part in _chunks([c.image_id for c in candidates]):
        for a in (db.query(Annotation).filter(Annotation.image_id.in_(part))
                  .order_by(Annotation.image_id, Annotation.annotation_id).all()):
            grouped.setdefault(a.image_id, []).append(a)
    return {c.image_id for c in candidates
            if _fingerprint(grouped.get(c.image_id, [])) == c.label_fingerprint
            and file_sha256(c.yolo_txt_path) == c.label_sha256}


def trained_image_count(db: Session, user_id: Optional[str] = None) -> int:
    q = (db.query(func.count(func.distinct(TrainingSnapshotImage.image_id)))
         .join(TrainingJob, TrainingJob.snapshot_id == TrainingSnapshotImage.snapshot_id)
         .filter(TrainingJob.status == JOB_COMPLETED))
    if user_id:
        q = q.join(Image, Image.image_id == TrainingSnapshotImage.image_id).filter(Image.user_id == user_id)
    return q.scalar() or 0


def label_counts(db: Session, user_id: Optional[str] = None) -> dict:
    owner = _owner_filter(user_id)
    total = db.query(func.count(Image.image_id)).filter(*owner).scalar() or 0
    eligible = db.query(func.count(Image.image_id)).filter(*owner, Image.training_sequence.isnot(None)).scalar() or 0
    awaiting = current_awaiting_review_ids(db, user_id)
    unlabeled_open = (db.query(func.count(Image.image_id))
                      .filter(*owner, Image.training_sequence.is_(None),
                              Image.status.notin_(UNAVAILABLE_STATUSES)).scalar() or 0)
    awaiting_open = 0
    for part in _chunks(sorted(awaiting)):
        awaiting_open += (db.query(func.count(Image.image_id))
                          .filter(Image.image_id.in_(part), Image.status.notin_(UNAVAILABLE_STATUSES)).scalar() or 0)
    labeled = eligible + len(awaiting)
    not_labeled = unlabeled_open - awaiting_open
    return {
        "total_images": total,
        "labeled_images": labeled,
        "not_labeled_images": not_labeled,
        "unavailable_images": total - labeled - not_labeled,
        "awaiting_review_images": len(awaiting),
        "trained_images": trained_image_count(db, user_id),
    }


def _batch_ids(db: Session, user_id: str, image_ids: list) -> dict:
    """image_id -> batch_id for images uploaded into the user's unexpired A7.1 batches."""
    if not image_ids:
        return {}
    rows = (db.query(UploadBatchItem.image_id, UploadBatchItem.batch_id)
            .join(UploadBatch, UploadBatch.batch_id == UploadBatchItem.batch_id)
            .filter(UploadBatchItem.image_id.in_(image_ids), UploadBatch.user_id == user_id,
                    UploadBatch.expires_at > datetime.now(timezone.utc))
            .all())
    return {image_id: batch_id for image_id, batch_id in rows}


def _annotation_counts(db: Session, image_ids: list) -> dict:
    if not image_ids:
        return {}
    return dict(db.query(Annotation.image_id, func.count(Annotation.annotation_id))
                .filter(Annotation.image_id.in_(image_ids)).group_by(Annotation.image_id).all())


def label_state(image: Image, awaiting: set, annotation_count: int) -> str:
    if image.training_sequence is not None or image.image_id in awaiting:
        return "labeled"
    if image.status in UNAVAILABLE_STATUSES:
        return "unavailable"
    return "in_progress" if annotation_count else "pending"


def pending_images(db: Session, user_id: str, limit: int, offset: int) -> dict:
    """The user's labelable images without a current finalized label, newest first."""
    awaiting = current_awaiting_review_ids(db, user_id)
    q = db.query(Image).filter(Image.user_id == user_id, Image.training_sequence.is_(None),
                               Image.status.notin_(UNAVAILABLE_STATUSES))
    if awaiting:
        q = q.filter(Image.image_id.notin_(sorted(awaiting)))
    total = q.count()
    page = q.order_by(Image.uploaded_at.desc(), Image.image_id).limit(limit).offset(offset).all()
    ids = [i.image_id for i in page]
    counts, batches = _annotation_counts(db, ids), _batch_ids(db, user_id, ids)
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "images": [{
            "image_id": i.image_id,
            "filename": i.original_filename,
            "status": i.status or "uploaded",
            "uploaded_at": i.uploaded_at.isoformat() if i.uploaded_at else None,
            "annotation_count": counts.get(i.image_id, 0),
            "label_state": label_state(i, awaiting, counts.get(i.image_id, 0)),
            "batch_id": batches.get(i.image_id),
        } for i in page],
    }


def submission_label_fields(db: Session, user_id: str, images: list) -> dict:
    """image_id -> {label_state, batch_id} for a page of the user's images (recent submissions)."""
    awaiting = current_awaiting_review_ids(db, user_id)
    ids = [i.image_id for i in images]
    counts, batches = _annotation_counts(db, ids), _batch_ids(db, user_id, ids)
    return {i.image_id: {"label_state": label_state(i, awaiting, counts.get(i.image_id, 0)),
                         "batch_id": batches.get(i.image_id)} for i in images}


def admin_overview(db: Session) -> dict:
    """Five admin cards + training progress. Unreliable parts are reported as None."""
    from app.services.training_dataset_service import get_training_progress

    counts = label_counts(db)
    try:
        progress = get_training_progress(db)
    except Exception:  # noqa: BLE001  (shown as "Not Available", never guessed)
        progress = None

    last_trained = (db.query(TrainingSnapshot.milestone_count, TrainingSnapshot.version, TrainingJob.completed_at)
                    .join(TrainingJob, TrainingJob.snapshot_id == TrainingSnapshot.snapshot_id)
                    .filter(TrainingJob.status == JOB_COMPLETED)
                    .order_by(TrainingSnapshot.milestone_count.desc())
                    .first())
    latest_job = (db.query(TrainingJob, TrainingSnapshot.milestone_count)
                  .outerjoin(TrainingSnapshot, TrainingSnapshot.snapshot_id == TrainingJob.snapshot_id)
                  .order_by(TrainingJob.created_at.desc())
                  .first())
    legacy_completed = (db.query(func.count(TrainingJob.job_id))
                        .filter(TrainingJob.snapshot_id.is_(None), TrainingJob.status == JOB_COMPLETED).scalar() or 0)
    active_model = _active_model(db)

    training = None
    if progress is not None:
        training = {
            "threshold": progress["threshold"],
            "eligible_images": progress["total_training_eligible_images"],
            "last_locked_milestone": progress["last_milestone"],
            "next_milestone": progress["next_milestone"],
            "images_since_last_milestone": progress["images_since_last_milestone"],
            "remaining_to_next_milestone": progress["remaining_to_next_milestone"],
            "milestone_reached": progress["ready"],
            "snapshot_count": progress["snapshot_count"],
        }
    return {
        **counts,
        "images_required_for_next_training": training["remaining_to_next_milestone"] if training else None,
        "training": training,
        "last_trained_milestone": ({"milestone": last_trained[0], "version": last_trained[1],
                                    "completed_at": last_trained[2].isoformat() if last_trained[2] else None}
                                   if last_trained else None),
        "latest_job": ({"status": latest_job[0].status, "version": latest_job[0].version,
                        "trigger": latest_job[0].trigger, "milestone": latest_job[1],
                        "created_at": latest_job[0].created_at.isoformat() if latest_job[0].created_at else None,
                        "completed_at": latest_job[0].completed_at.isoformat() if latest_job[0].completed_at else None}
                       if latest_job else None),
        # completed jobs without a snapshot cannot be tied to images; they never count as trained images
        "legacy_completed_jobs_without_snapshot": legacy_completed,
        "active_model": active_model,
    }


def _snapshot_milestone(db: Session, snapshot_id: Optional[int]) -> Optional[int]:
    if snapshot_id is None:
        return None
    return (db.query(TrainingSnapshot.milestone_count)
            .filter(TrainingSnapshot.snapshot_id == snapshot_id).scalar())


def _active_model(db: Session) -> Optional[dict]:
    """The serving model, only with lifecycle evidence: an active A5 deployment record,
    else a legacy is_current model version. None when neither exists."""
    from app.models.training import ModelDeployment, ModelVersion

    dep = (db.query(ModelDeployment).filter(ModelDeployment.status == "active")
           .order_by(ModelDeployment.requested_at.desc()).first())
    if dep is not None:
        return {"source": "deployment", "version": dep.model_version,
                "milestone": _snapshot_milestone(db, dep.snapshot_id),
                "activated_at": dep.finished_at.isoformat() if dep.finished_at else None}
    current = db.query(ModelVersion).filter(ModelVersion.is_current.is_(True)).first()
    if current is not None:
        snapshot_id = db.query(TrainingJob.snapshot_id).filter(TrainingJob.job_id == current.job_id).scalar()
        return {"source": "model_version", "version": current.version,
                "milestone": _snapshot_milestone(db, snapshot_id),
                "activated_at": current.updated_at.isoformat() if current.updated_at else None}
    return None
