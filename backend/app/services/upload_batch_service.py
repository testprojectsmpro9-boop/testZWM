"""
Upload batch service (v1.1.0 Block A7.1 Part 2).

Ownership is enforced in every query: a batch is only ever loaded together with
the requesting user's id, and a foreign batch is indistinguishable from a
missing one (404).  Purging expired batches deletes batch/item rows only; images
and their files (temporary or permanent) are never touched here.
"""
from datetime import datetime, timedelta, timezone

from fastapi import HTTPException, status
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import settings
from app.models.image import Image
from app.models.upload_batch import (BATCH_ABANDONED, BATCH_COMPLETED, BATCH_OPEN, ITEM_EXPIRED, ITEM_FAILED,
                                     ITEM_PENDING, ITEM_REMOVED, ITEM_UPLOADED, UploadBatch, UploadBatchItem)

_EXPIRED_IMAGE_STATUS = "expired_cleaned"


def _now():
    return datetime.now(timezone.utc)


def _iso(dt):
    return dt.isoformat() if dt else None


def _not_found():
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Upload batch not found.")


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------

def derived_state(item: UploadBatchItem, image_status) -> str:
    if item.state != ITEM_UPLOADED:
        return item.state
    if item.image_id is None:
        return ITEM_REMOVED                 # the image was deleted after upload
    if image_status == _EXPIRED_IMAGE_STATUS:
        return ITEM_EXPIRED                 # the 7-day temporary cleanup removed its file
    return ITEM_UPLOADED


def _items_with_image_status(db: Session, batch_ids):
    rows = (db.query(UploadBatchItem, Image.status)
            .outerjoin(Image, Image.image_id == UploadBatchItem.image_id)
            .filter(UploadBatchItem.batch_id.in_(batch_ids))
            .order_by(UploadBatchItem.batch_id, UploadBatchItem.position)
            .all())
    grouped = {}
    for item, image_status in rows:
        grouped.setdefault(item.batch_id, []).append((item, image_status))
    return grouped


def _counts(rows) -> dict:
    counts = {s: 0 for s in (ITEM_PENDING, ITEM_UPLOADED, ITEM_FAILED, ITEM_EXPIRED, ITEM_REMOVED)}
    for item, image_status in rows:
        counts[derived_state(item, image_status)] += 1
    return counts


def item_dict(item: UploadBatchItem, image_status) -> dict:
    return {
        "position": item.position,
        "state": derived_state(item, image_status),
        "original_filename": item.original_filename,
        "size_bytes": item.size_bytes,
        "sha256": item.sha256,
        "image_id": item.image_id,
        "image_status": image_status,
        "error_code": item.error_code,
        "error_message": item.error_message,
        "attempt_count": item.attempt_count,
        "last_attempt_at": _iso(item.last_attempt_at),
    }


def batch_dict(batch: UploadBatch, rows, with_items: bool) -> dict:
    out = {
        "batch_id": batch.batch_id,
        "client_batch_key": batch.client_batch_key,
        "status": batch.status,
        "expected_count": batch.expected_count,
        "counts": _counts(rows),
        "created_at": _iso(batch.created_at),
        "updated_at": _iso(batch.updated_at),
        "closed_at": _iso(batch.closed_at),
        "expires_at": _iso(batch.expires_at),
    }
    if with_items:
        out["items"] = [item_dict(i, s) for i, s in rows]
    return out


def get_owned_batch(db: Session, user_id: str, batch_id: str, lock: bool = False) -> UploadBatch:
    q = db.query(UploadBatch).filter(UploadBatch.batch_id == batch_id, UploadBatch.user_id == user_id,
                                     UploadBatch.expires_at > _now())
    if lock:
        q = q.with_for_update()
    batch = q.first()
    if batch is None:
        raise _not_found()
    return batch


def batch_detail(db: Session, batch: UploadBatch) -> dict:
    return batch_dict(batch, _items_with_image_status(db, [batch.batch_id]).get(batch.batch_id, []), True)


def list_batches(db: Session, user_id: str, only_open: bool, limit: int) -> list:
    q = db.query(UploadBatch).filter(UploadBatch.user_id == user_id, UploadBatch.expires_at > _now())
    if only_open:
        q = q.filter(UploadBatch.status == BATCH_OPEN)
    batches = q.order_by(UploadBatch.created_at.desc()).limit(limit).all()
    grouped = _items_with_image_status(db, [b.batch_id for b in batches]) if batches else {}
    return [batch_dict(b, grouped.get(b.batch_id, []), False) for b in batches]


# ---------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------

def purge_expired_batches(db: Session) -> int:
    """Delete batches past their retention window (rows only; images/files are never touched)."""
    expired = db.query(UploadBatch.batch_id).filter(UploadBatch.expires_at <= _now())
    ids = [row[0] for row in expired.limit(500).all()]
    if not ids:
        return 0
    db.query(UploadBatchItem).filter(UploadBatchItem.batch_id.in_(ids)).delete(synchronize_session=False)
    db.query(UploadBatch).filter(UploadBatch.batch_id.in_(ids)).delete(synchronize_session=False)
    db.commit()
    return len(ids)


def _manifest(items) -> list:
    return [(i["position"], i["sha256"], i["size_bytes"]) for i in sorted(items, key=lambda x: x["position"])]


def create_batch(db: Session, user_id: str, client_batch_key: str, items: list):
    """Create a batch; re-sending the same key and manifest returns the existing one (created=False)."""
    if len(items) > settings.MAX_UPLOAD_BATCH_FILES:
        raise HTTPException(status_code=422, detail=f"A batch can contain at most {settings.MAX_UPLOAD_BATCH_FILES} images.")
    if sorted(i["position"] for i in items) != list(range(len(items))):
        raise HTTPException(status_code=422, detail="Item positions must be 0..n-1, each used once.")

    def existing():
        return (db.query(UploadBatch)
                .filter(UploadBatch.user_id == user_id, UploadBatch.client_batch_key == client_batch_key)
                .first())

    def replay(batch):
        rows = _items_with_image_status(db, [batch.batch_id]).get(batch.batch_id, [])
        stored = [(i.position, i.sha256, i.size_bytes) for i, _ in rows]
        if stored != _manifest(items):
            raise HTTPException(status_code=409, detail="This batch key was already used for different files.")
        return batch, False

    batch = existing()
    if batch is not None:
        return replay(batch)

    open_count = (db.query(func.count(UploadBatch.batch_id))
                  .filter(UploadBatch.user_id == user_id, UploadBatch.status == BATCH_OPEN,
                          UploadBatch.expires_at > _now())
                  .scalar())
    if open_count >= settings.MAX_OPEN_UPLOAD_BATCHES:
        raise HTTPException(status_code=409, detail="Too many unfinished upload batches. "
                                                    "Finish or discard one before starting another.")

    now = _now()
    batch = UploadBatch(user_id=user_id, client_batch_key=client_batch_key, status=BATCH_OPEN,
                        expected_count=len(items), created_at=now, updated_at=now,
                        expires_at=now + timedelta(days=settings.TEMP_EXPIRY_DAYS))
    try:
        # The unique (user_id, client_batch_key) violation of a concurrent create can
        # surface at the flush or at the commit; both are handled below.
        db.add(batch)
        db.flush()
        for i in items:
            db.add(UploadBatchItem(batch_id=batch.batch_id, position=i["position"], sha256=i["sha256"],
                                   original_filename=i["filename"][:255], size_bytes=i["size_bytes"],
                                   state=ITEM_PENDING, attempt_count=0, created_at=now, updated_at=now))
        db.commit()
    except IntegrityError:
        # A concurrent create with the same key won the race: return that batch.
        db.rollback()
        batch = existing()
        if batch is None:
            raise
        return replay(batch)
    return batch, True


def close_batch(db: Session, user_id: str, batch_id: str) -> UploadBatch:
    batch = get_owned_batch(db, user_id, batch_id, lock=True)
    if batch.status == BATCH_OPEN:
        remaining = (db.query(func.count(UploadBatchItem.item_id))
                     .filter(UploadBatchItem.batch_id == batch.batch_id, UploadBatchItem.state != ITEM_UPLOADED)
                     .scalar())
        batch.status = BATCH_COMPLETED if remaining == 0 else BATCH_ABANDONED
        batch.closed_at = batch.updated_at = _now()
    db.commit()
    return batch


# ---------------------------------------------------------------------------
# hooks used by POST /api/images/upload
# ---------------------------------------------------------------------------

def lock_item_for_upload(db: Session, user_id: str, batch_id: str, position: int) -> UploadBatchItem:
    """Load and row-lock the caller's item; concurrent retries of one item are serialised here."""
    item = (db.query(UploadBatchItem)
            .join(UploadBatch, UploadBatch.batch_id == UploadBatchItem.batch_id)
            .filter(UploadBatchItem.batch_id == batch_id, UploadBatchItem.position == position,
                    UploadBatch.user_id == user_id, UploadBatch.expires_at > _now())
            .with_for_update(of=UploadBatchItem)
            .first())
    if item is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Upload batch item not found.")
    return item


def batch_status(db: Session, batch_id: str) -> str:
    return db.query(UploadBatch.status).filter(UploadBatch.batch_id == batch_id).scalar()


def mark_uploaded(db: Session, item: UploadBatchItem, image_id: str) -> None:
    """Stage the item update in the caller's transaction (committed together with the image row)."""
    now = _now()
    item.state = ITEM_UPLOADED
    item.image_id = image_id
    item.error_code = item.error_message = None
    item.attempt_count = (item.attempt_count or 0) + 1
    item.last_attempt_at = item.updated_at = now
    db.flush()
    # Lock the batch row only now (short, after the item lock: same order everywhere, no
    # deadlock), so the last of several concurrent uploads sees the others committed.
    batch = db.query(UploadBatch).filter(UploadBatch.batch_id == item.batch_id).with_for_update().one()
    batch.updated_at = now
    remaining = (db.query(func.count(UploadBatchItem.item_id))
                 .filter(UploadBatchItem.batch_id == item.batch_id, UploadBatchItem.state != ITEM_UPLOADED)
                 .scalar())
    if remaining == 0 and batch.status == BATCH_OPEN:
        batch.status = BATCH_COMPLETED
        batch.closed_at = now


# ---------------------------------------------------------------------------
# batch labeling (Block A8): label progress is derived from persisted state only
# ---------------------------------------------------------------------------

LABEL_PENDING = "pending"            # uploaded, no annotation yet
LABEL_IN_PROGRESS = "in_progress"    # annotations saved, labeling not finalized
LABEL_LABELED = "labeled"            # the current label revision is finalized (may await review)
LABEL_UNAVAILABLE = "unavailable"    # not uploaded, failed, removed or expired


def _label_state(db: Session, image, upload_state: str, annotation_count: int) -> str:
    from app.services.training_dataset_service import _finalized_revision_is_current
    if upload_state != ITEM_UPLOADED or image is None:
        return LABEL_UNAVAILABLE
    if image.training_sequence is not None or _finalized_revision_is_current(db, image):
        return LABEL_LABELED
    return LABEL_IN_PROGRESS if annotation_count else LABEL_PENDING


def labeling_summary(db: Session, batch: UploadBatch) -> dict:
    """Ordered label progress of a batch's images, recomputed from the database every time."""
    from app.models.annotation import Annotation

    counts = dict(db.query(Annotation.image_id, func.count(Annotation.annotation_id))
                  .join(UploadBatchItem, UploadBatchItem.image_id == Annotation.image_id)
                  .filter(UploadBatchItem.batch_id == batch.batch_id)
                  .group_by(Annotation.image_id).all())
    rows = (db.query(UploadBatchItem, Image)
            .outerjoin(Image, (Image.image_id == UploadBatchItem.image_id) & (Image.user_id == batch.user_id))
            .filter(UploadBatchItem.batch_id == batch.batch_id)
            .order_by(UploadBatchItem.position)
            .all())
    items = []
    for item, image in rows:
        upload_state = derived_state(item, image.status if image else None)
        if image is None and upload_state == ITEM_UPLOADED:
            upload_state = ITEM_REMOVED
        n = counts.get(item.image_id, 0) if image is not None else 0
        state = _label_state(db, image, upload_state, n)
        items.append({
            "position": item.position,
            "image_id": item.image_id if image is not None else None,
            "original_filename": item.original_filename,
            "upload_state": upload_state,
            "label_state": state,
            "annotation_count": n,
            "awaiting_review": state == LABEL_LABELED and image.training_sequence is None,
        })
    labelable = [i for i in items if i["label_state"] != LABEL_UNAVAILABLE]
    labeled = sum(i["label_state"] == LABEL_LABELED for i in labelable)
    uploads_pending = batch.status == BATCH_OPEN and any(i["upload_state"] == ITEM_PENDING for i in items)
    return {
        "batch_id": batch.batch_id,
        "status": batch.status,
        "expected_count": batch.expected_count,
        "created_at": _iso(batch.created_at),
        "labelable_count": len(labelable),
        "labeled_count": labeled,
        "first_pending_image_id": next((i["image_id"] for i in labelable if i["label_state"] != LABEL_LABELED), None),
        # all uploaded files labeled; uploads that may still arrive keep the batch incomplete
        "labeling_complete": bool(labelable) and labeled == len(labelable) and not uploads_pending,
        "items": items,
    }


def owned_batch_image(db: Session, user_id: str, batch_id: str, image_id: str) -> Image:
    """The caller's image, only if it was uploaded into the caller's (unexpired) batch."""
    batch = get_owned_batch(db, user_id, batch_id)
    image = (db.query(Image)
             .join(UploadBatchItem, UploadBatchItem.image_id == Image.image_id)
             .filter(UploadBatchItem.batch_id == batch.batch_id, Image.image_id == image_id,
                     Image.user_id == user_id)
             .first())
    if image is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found in this batch.")
    return image


def record_failure(db: Session, user_id: str, batch_id: str, position: int, code: str, message: str) -> None:
    """Persist a failed attempt in its own transaction (the upload's transaction was rolled back)."""
    try:
        item = lock_item_for_upload(db, user_id, batch_id, position)
        if item.state != ITEM_UPLOADED:          # a concurrent retry may have succeeded meanwhile
            item.state = ITEM_FAILED
            item.error_code = code[:40]
            item.error_message = message[:255]
            item.attempt_count = (item.attempt_count or 0) + 1
            item.last_attempt_at = item.updated_at = _now()
        db.commit()
    except Exception:
        db.rollback()
