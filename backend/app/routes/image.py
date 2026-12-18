"""
Image routes.

POST /upload           – Upload and validate a new image
GET  /                 – List images for the current user
GET  /{image_id}       – Get a single image record
DELETE /{image_id}     – Delete an image (only non-approved)

Storage structure:
  uploads/temporary/{user_id}/{image_id}{ext}   ← initial save location
  uploads/permanent/{user_id}/{image_id}{ext}   ← after promotion
"""
import logging
import os
import uuid
import shutil
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.image import Image
from app.models.user import User
from app.dependencies.auth import get_current_user
from app.config import settings
from app.services.image_validator import validate_image

logger = logging.getLogger(__name__)

router = APIRouter()

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@router.get("/health")
def health_check():
    return {"status": "ok", "service": "image"}


from typing import Optional
from fastapi import Form
from sqlalchemy import func
from app.models.category import Category
from app.services.image_validator import validate_image, validate_ai_category_match
from app.dependencies.upload_rate_limit import enforce_upload_rate_limit

_COPY_CHUNK_BYTES = 1024 * 1024


class _FileTooLarge(Exception):
    pass


def _save_upload_limited(source, destination: str, max_bytes: int) -> str:
    """Stream ``source`` to ``destination``, stopping as soon as ``max_bytes`` is exceeded.
    Returns the SHA-256 (hex) of the bytes written."""
    import hashlib
    digest = hashlib.sha256()
    written = 0
    with open(destination, "wb") as out:
        while True:
            chunk = source.read(_COPY_CHUNK_BYTES)
            if not chunk:
                return digest.hexdigest()
            written += len(chunk)
            if written > max_bytes:
                raise _FileTooLarge()
            digest.update(chunk)
            out.write(chunk)


def _discard_temp_file(path: str) -> None:
    """Best-effort removal of a temporary upload; never masks the error being handled."""
    from app.services.fs_safety import remove_file_within
    try:
        remove_file_within(path, settings.UPLOAD_FOLDER, logger)
    except OSError as exc:
        logger.error("UPLOAD_TEMP_CLEANUP_FAILED | %s", type(exc).__name__)


class _FileMismatch(HTTPException):
    """The bytes sent for a batch position are not the file registered for it (A7.1 Part 2)."""


_BATCH_ERROR_CODES = {400: "invalid_image", 413: "too_large", 422: "invalid_request"}


def _existing_image_response(db: Session, image: Image) -> dict:
    """Same keys as a fresh upload, for an idempotent batch retry (no new row, file or credits)."""
    category = (db.query(Category).filter(Category.category_id == image.selected_category_id).first()
                if image.selected_category_id is not None else None)
    return {
        "message": "Image already uploaded",
        "image_id": image.image_id,
        "status": image.status,
        "validation": None,
        "validation_result": image.validation_result,
        "validation_reason": image.validation_reason,
        "ai_predicted_category": image.ai_predicted_category,
        "ai_confidence_score": image.ai_confidence_score,
        "selected_category_id": image.selected_category_id,
        "selected_category_name": category.class_name if category else None,
        "credits_awarded": image.credits_awarded,
        "uploaded_at": str(image.uploaded_at) if image.uploaded_at else None,
    }


@router.post("/upload", status_code=status.HTTP_201_CREATED)
def upload_image(
    file: UploadFile = File(...),
    selected_category_id: Optional[int] = Form(None),
    category_id: Optional[int] = Form(None),
    batch_id: Optional[str] = Form(None),
    batch_position: Optional[int] = Form(None),
    current_user: User = Depends(enforce_upload_rate_limit),
    db: Session = Depends(get_db),
):
    """
    Upload and validate an image against user-selected admin category.

    - Validates image extension, corrupt file check, and format.
    - Validates category exists and is active.
    - Runs independent AI prediction vs user-selected class validation:
      - High confidence match (>=80%) -> AUTO_ACCEPTED ('approved')
      - Low confidence / Mismatch / Unsupported class -> PENDING_ADMIN_REVIEW ('pending_admin_review')

    Block A7.1 Part 2: with ``batch_id`` + ``batch_position`` the upload fills that
    position of one of the caller's upload batches. The image row and the batch item
    are committed together; a retry of an already uploaded position returns the
    existing image (200) instead of creating another; the file must match the
    SHA-256 registered for the position (409 otherwise). Without them the endpoint
    behaves exactly as before.
    """
    # Check Platform Maintenance Mode from SystemSetting
    from app.models.setting import SystemSetting
    sys_setting = db.query(SystemSetting).filter(SystemSetting.id == 1).first()
    if sys_setting and sys_setting.maintenance_mode:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Platform Maintenance Mode is currently active. Uploads are temporarily locked during maintenance."
        )

    if batch_id is None and batch_position is None:
        return _ingest_upload(file, selected_category_id, category_id, current_user, db)
    if batch_id is None or batch_position is None:
        raise HTTPException(status_code=422, detail="batch_id and batch_position must be sent together.")

    from app.models.upload_batch import BATCH_OPEN, ITEM_UPLOADED
    from app.services import upload_batch_service as batches

    # Row lock on the item: concurrent retries of the same position run one at a time.
    item = batches.lock_item_for_upload(db, current_user.user_id, batch_id, batch_position)
    batch_info = {"batch_id": batch_id, "position": batch_position}
    if item.state == ITEM_UPLOADED:
        image = db.query(Image).filter(Image.image_id == item.image_id).first() if item.image_id else None
        if image is None:
            db.rollback()
            raise HTTPException(status_code=409, detail="The image uploaded for this position was removed. "
                                                        "It cannot be uploaded again in this batch.")
        body = _existing_image_response(db, image)
        body.update({"duplicate_retry": True,
                     "batch": {**batch_info, "item_state": ITEM_UPLOADED,
                               "batch_status": batches.batch_status(db, batch_id)}})
        db.commit()                                   # releases the row lock
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=status.HTTP_200_OK, content=body)
    if batches.batch_status(db, batch_id) != BATCH_OPEN:
        db.rollback()
        raise HTTPException(status_code=409, detail="This upload batch is closed.")

    try:
        result = _ingest_upload(file, selected_category_id, category_id, current_user, db, batch_item=item)
    except _FileMismatch:
        raise
    except HTTPException as exc:
        batches.record_failure(db, current_user.user_id, batch_id, batch_position,
                               _BATCH_ERROR_CODES.get(exc.status_code, "rejected"), str(exc.detail))
        raise
    except Exception:
        batches.record_failure(db, current_user.user_id, batch_id, batch_position, "server_error",
                               "The upload failed because of a server error. Please retry.")
        raise
    result["batch"] = {**batch_info, "item_state": ITEM_UPLOADED, "batch_status": batches.batch_status(db, batch_id)}
    return result


def _ingest_upload(file: UploadFile, selected_category_id, category_id, current_user: User, db: Session,
                   batch_item=None) -> dict:
    """Validate, store and record one uploaded image (the v1.0-A7.1 single-image path)."""
    # Validate extension
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        shown = ext if len(ext) <= 16 else ext[:16] + "..."   # client-supplied; keep the echo short
        raise HTTPException(
            status_code=400,
            detail=f"File type '{shown}' not allowed. Use: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    target_category_id = selected_category_id if selected_category_id is not None else category_id
    selected_category = None

    if target_category_id is not None:
        selected_category = db.query(Category).filter(Category.category_id == target_category_id).first()
        if not selected_category:
            raise HTTPException(status_code=400, detail=f"Category ID {target_category_id} not found.")
        if not selected_category.is_active:
            raise HTTPException(status_code=400, detail=f"Category '{selected_category.class_name}' is currently inactive.")

    # Generate IDs and paths
    image_id = str(uuid.uuid4())
    safe_filename = f"{image_id}{ext}"
    user_id = current_user.user_id

    # Temporary storage directory: uploads/temporary/{user_id}/
    temp_dir = os.path.join(settings.UPLOAD_FOLDER, "temporary", user_id)
    os.makedirs(temp_dir, exist_ok=True)
    file_path = os.path.join(temp_dir, safe_filename)

    # Everything from the first byte written until the commit is guarded: on any
    # failure (too large, invalid image, AI check, database) the transaction is
    # rolled back and the temporary file removed, so no orphan file or row remains (A7.1).
    committed = False
    try:
        # Save file to disk, streaming, with the per-file cap (A7.1)
        try:
            content_sha256 = _save_upload_limited(file.file, file_path, settings.MAX_UPLOAD_FILE_BYTES)
        except _FileTooLarge:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Image file is too large. The maximum size is {settings.MAX_UPLOAD_FILE_BYTES / (1024 * 1024):.0f} MB.",
            )
        if batch_item is not None and content_sha256 != batch_item.sha256:
            raise _FileMismatch(status_code=409, detail="This file does not match the image selected for this "
                                                        "position of the batch.")

        # 1. Run basic image format/corruption checks
        base_validation = validate_image(file_path)
        if not base_validation["valid"]:
            reason_key = base_validation.get("reason", "")
            checks = base_validation.get("checks", {})
            err_msg = f"Image validation failed: {reason_key}"
            if reason_key in checks and isinstance(checks[reason_key], dict) and "message" in checks[reason_key]:
                err_msg = checks[reason_key]["message"]
            raise HTTPException(status_code=400, detail=err_msg)

        # 2. Run AI Class Match Validation
        ai_predicted_cat = None
        ai_conf_score = None
        val_result = "UNSPECIFIED_CATEGORY"
        val_status = "uploaded"
        val_reason = "No category selected."
        is_val = False

        prediction_record = None
        if selected_category:
            ai_eval = validate_ai_category_match(file_path, selected_category.class_name)
            inference = ai_eval.pop("_inference", None)
            if inference is not None:
                # Block A6.1: the AI check ran a real inference -> immutable provenance,
                # committed together with the image row below.
                from app.models.prediction import SOURCE_UPLOAD_VALIDATION, STATUS_FAILED, STATUS_SUCCEEDED
                from app.services import prediction_service as ps
                prediction_record = ps.new_record(
                    source=SOURCE_UPLOAD_VALIDATION,
                    status=STATUS_FAILED if inference.get("error") else STATUS_SUCCEEDED,
                    identity=ps.resolve_deployed_identity(db, inference.get("identity")),
                    detections=inference.get("detections") or [], confidence_is_model_score=True,
                    image_id=image_id, requested_by=user_id, class_names=inference.get("class_names"),
                    result={k: ai_eval.get(k) for k in ("predicted_category", "confidence", "validation_result")},
                    request_params={**(inference.get("params") or {}), "selected_category": selected_category.class_name},
                    error=inference.get("error"),
                )
            ai_predicted_cat = ai_eval.get("predicted_category")
            ai_conf_score = ai_eval.get("confidence")
            val_result = ai_eval.get("validation_result")
            val_status = ai_eval.get("status")
            val_reason = ai_eval.get("reason")
            is_val = ai_eval.get("is_validated", False)

        # Compute expiry
        now = datetime.now(timezone.utc)
        expires_at = now + timedelta(days=settings.TEMP_EXPIRY_DAYS)

        # Award credits if auto-accepted
        credits = 0
        reward_given = False
        if val_status == "approved":
            credits = 10
            reward_given = True
            # Atomic SQL increments: concurrent uploads must not lose each other's credits (A7.1).
            current_user.reward_points = func.coalesce(User.reward_points, 0) + 10
            current_user.image_count = func.coalesce(User.image_count, 0) + 1

        # Create DB record
        new_image = Image(
            image_id=image_id,
            user_id=user_id,
            original_filename=(file.filename or safe_filename)[:255],
            storage_type="local",
            temp_s3_path=file_path,
            selected_category_id=selected_category.category_id if selected_category else None,
            ai_predicted_category=ai_predicted_cat,
            ai_confidence_score=ai_conf_score,
            validation_result=val_result,
            validation_reason=val_reason,
            status=val_status,
            is_validated=is_val,
            reward_given=reward_given,
            credits_awarded=credits,
            temporary_expires_at=expires_at,
        )
        db.add(new_image)
        if prediction_record is not None:
            db.add(prediction_record)
        if batch_item is not None:
            # A7.1 Part 2: insert the image first (the item references it), then stage the
            # item/batch update; both are committed by the single commit below.
            db.flush()
            from app.services.upload_batch_service import mark_uploaded
            mark_uploaded(db, batch_item, image_id)
        db.commit()
        committed = True
        db.refresh(new_image)
    finally:
        if not committed:
            db.rollback()
            _discard_temp_file(file_path)

    return {
        "message": "Image uploaded successfully",
        "image_id": image_id,
        "status": new_image.status,
        "validation": base_validation,
        "validation_result": new_image.validation_result,
        "validation_reason": new_image.validation_reason,
        "ai_predicted_category": new_image.ai_predicted_category,
        "ai_confidence_score": new_image.ai_confidence_score,
        "selected_category_id": new_image.selected_category_id,
        "selected_category_name": selected_category.class_name if selected_category else None,
        "credits_awarded": new_image.credits_awarded,
        "uploaded_at": str(new_image.uploaded_at) if new_image.uploaded_at else None,
    }


    logger.info(
        "IMAGE_UPLOADED | image_id=%s | user_id=%s | status=%s | expires_at=%s",
        image_id, user_id, img_status, expires_at.isoformat(),
    )

    return {
        "image_id": new_image.image_id,
        "original_filename": new_image.original_filename,
        "status": new_image.status,
        "validation": validation_result,
    }


@router.get("/")
def list_images(
    skip: int = 0,
    limit: int = 50,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    images = (
        db.query(Image)
        .filter(Image.user_id == current_user.user_id)
        .order_by(Image.uploaded_at.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )
    results = [
        {
            "image_id": img.image_id,
            "original_filename": img.original_filename,
            "status": img.status,
            "is_validated": img.is_validated,
            "credits_awarded": img.credits_awarded,
            "uploaded_at": str(img.uploaded_at) if img.uploaded_at else None,
        }
        for img in images
    ]
    return {"images": results, "count": len(results)}


@router.get("/{image_id}")
def get_image(
    image_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    image = db.query(Image).filter(Image.image_id == image_id).first()
    if not image:
        raise HTTPException(status_code=404, detail="Image not found")

    # Owner or admin
    if image.user_id != current_user.user_id and current_user.role != "admin":
        raise HTTPException(status_code=403, detail="Not authorized to view this image")

    return {
        "image_id": image.image_id,
        "user_id": image.user_id,
        "original_filename": image.original_filename,
        "storage_type": image.storage_type,
        "status": image.status,
        "is_validated": image.is_validated,
        "reward_given": image.reward_given,
        "credits_awarded": image.credits_awarded,
        "uploaded_at": str(image.uploaded_at) if image.uploaded_at else None,
        "validated_at": str(image.validated_at) if image.validated_at else None,
        "temporary_expires_at": str(image.temporary_expires_at) if image.temporary_expires_at else None,
        "annotated_at": str(image.annotated_at) if image.annotated_at else None,
        "converted_at": str(image.converted_at) if image.converted_at else None,
        "permanent_at": str(image.permanent_at) if image.permanent_at else None,
        "yolo_txt_path": image.yolo_txt_path,
    }


@router.delete("/{image_id}")
def delete_image(
    image_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    image = db.query(Image).filter(Image.image_id == image_id).first()
    if not image:
        raise HTTPException(status_code=404, detail="Image not found")

    if image.user_id != current_user.user_id:
        raise HTTPException(status_code=403, detail="Not authorized to delete this image")

    if image.status == "approved":
        raise HTTPException(status_code=400, detail="Cannot delete an approved image")
    # Reward history references the image (reward_transactions.image_id FK): a rewarded
    # image is kept so the points ledger stays intact (an approved upload that was already
    # promoted keeps status 'permanent', so the check above alone does not cover it).
    from app.models.user import RewardTransaction
    if db.query(RewardTransaction.transaction_id).filter(RewardTransaction.image_id == image.image_id).first():
        raise HTTPException(status_code=400, detail="Cannot delete an image that has earned reward points")

    # Training data must stay reproducible: never hard-delete eligible/snapshotted images.
    from app.services.training_dataset_service import image_deletion_block_reason
    block_reason = image_deletion_block_reason(db, image)
    if block_reason:
        raise HTTPException(status_code=409, detail=block_reason)

    # Delete stored files -- only inside the configured upload root (A6.0): a path
    # stored in the database is never trusted to point at a safe location.
    from app.services.fs_safety import remove_file_within
    for stored in (image.temp_s3_path, image.permanent_s3_path):
        remove_file_within(stored, settings.UPLOAD_FOLDER, logger)

    db.delete(image)
    db.commit()
    return {"message": "Image deleted successfully"}


@router.get("/{image_id}/file")
def get_image_file(
    image_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Serve the raw image file securely to authenticated owner or admin."""
    image = db.query(Image).filter(Image.image_id == image_id).first()
    if not image:
        raise HTTPException(status_code=404, detail="Image not found")

    # Authorize: owner or admin
    if image.user_id != current_user.user_id and current_user.role != "admin":
        raise HTTPException(status_code=403, detail="Not authorized to access this image file")

    path = image.permanent_s3_path or image.temp_s3_path
    if not path or not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Image file not found on disk")

    from fastapi.responses import FileResponse
    # Private, per-user content: a browser cache keyed only by URL must never answer a
    # later request (another account, or an expired session) with these bytes.
    return FileResponse(path, headers={"Cache-Control": "private, no-store"})

