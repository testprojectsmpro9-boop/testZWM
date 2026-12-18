"""
Multi-image upload batches (v1.1.0 Block A7.1 Part 2).

A batch is recovery metadata for one multi-image upload: who owns it, which file
belongs at which position (by SHA-256), and how far each file got.  Images are
still created only by POST /api/images/upload; an item merely points at the
image its upload produced.  Deleting a batch never touches images or files:
items reference images with ON DELETE SET NULL in the other direction only.

Item states stored here are the upload states (pending / uploaded / failed).
"expired" and "removed" are derived when reading, from the linked image (its
status "expired_cleaned", or the link being cleared because it was deleted), so
the image lifecycle code needs no knowledge of batches.
"""
import uuid
from datetime import datetime, timezone

from sqlalchemy import (BigInteger, CheckConstraint, Column, DateTime, ForeignKey, Index, Integer, String,
                        UniqueConstraint)

from app.database import Base

BATCH_OPEN = "open"
BATCH_COMPLETED = "completed"
BATCH_ABANDONED = "abandoned"
BATCH_STATUSES = (BATCH_OPEN, BATCH_COMPLETED, BATCH_ABANDONED)

ITEM_PENDING = "pending"
ITEM_UPLOADED = "uploaded"
ITEM_FAILED = "failed"
ITEM_STATES = (ITEM_PENDING, ITEM_UPLOADED, ITEM_FAILED)
# derived (read-only) states
ITEM_EXPIRED = "expired"
ITEM_REMOVED = "removed"


def _now():
    return datetime.now(timezone.utc)


def _in(column: str, values) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


class UploadBatch(Base):
    __tablename__ = "upload_batches"

    batch_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(String(36), ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False)
    # Client-generated idempotency key: re-sending the same create returns the same batch.
    client_batch_key = Column(String(64), nullable=False)
    status = Column(String(20), nullable=False, default=BATCH_OPEN)
    expected_count = Column(Integer, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_now)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_now)
    closed_at = Column(DateTime(timezone=True), nullable=True)
    expires_at = Column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        UniqueConstraint("user_id", "client_batch_key", name="uq_upload_batches_user_key"),
        CheckConstraint(_in("status", BATCH_STATUSES), name="ck_upload_batches_status"),
        CheckConstraint("expected_count >= 1", name="ck_upload_batches_expected_count"),
        Index("ix_upload_batches_user_status", "user_id", "status"),
        Index("ix_upload_batches_expires_at", "expires_at"),
    )


class UploadBatchItem(Base):
    __tablename__ = "upload_batch_items"

    item_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    batch_id = Column(String(36), ForeignKey("upload_batches.batch_id", ondelete="CASCADE"), nullable=False)
    position = Column(Integer, nullable=False)
    # SHA-256 of the file selected for this position; identical content may appear
    # at several positions, so it is deliberately not unique within a batch.
    sha256 = Column(String(64), nullable=False)
    original_filename = Column(String(255), nullable=False)
    size_bytes = Column(BigInteger, nullable=False)
    state = Column(String(20), nullable=False, default=ITEM_PENDING)
    image_id = Column(String(36), ForeignKey("images.image_id", ondelete="SET NULL"), nullable=True)
    error_code = Column(String(40), nullable=True)
    error_message = Column(String(255), nullable=True)
    attempt_count = Column(Integer, nullable=False, default=0)
    last_attempt_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_now)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_now)

    __table_args__ = (
        UniqueConstraint("batch_id", "position", name="uq_upload_batch_items_position"),
        # An image belongs to at most one batch item.
        UniqueConstraint("image_id", name="uq_upload_batch_items_image"),
        CheckConstraint("position >= 0", name="ck_upload_batch_items_position"),
        CheckConstraint(_in("state", ITEM_STATES), name="ck_upload_batch_items_state"),
        CheckConstraint("attempt_count >= 0", name="ck_upload_batch_items_attempts"),
        CheckConstraint("size_bytes >= 0", name="ck_upload_batch_items_size"),
        CheckConstraint("length(sha256) = 64", name="ck_upload_batch_items_sha256"),
    )
