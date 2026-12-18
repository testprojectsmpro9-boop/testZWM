"""
Upload batch routes (v1.1.0 Block A7.1 Part 2).

POST /                    – create a batch (idempotent per client_batch_key)
GET  /                    – list the caller's batches (?status=open|all, ?labeling=pending)
GET  /{batch_id}          – one owned batch with its ordered items
POST /{batch_id}/close    – finish/discard a batch (idempotent)
GET  /{batch_id}/labeling – label progress of the batch's images (Block A8)
GET  /{batch_id}/images/{image_id}/annotations – saved annotations of one batch image (A8)

Files are uploaded through the existing POST /api/images/upload with the optional
batch_id + batch_position form fields; these routes only manage the metadata.
Every route requires an access token and only ever sees the caller's batches.
"""
from typing import List, Optional

from fastapi import APIRouter, Depends, Query, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from app.database import get_db
from app.dependencies.auth import get_current_user
from app.models.user import User
from app.services import upload_batch_service as svc

router = APIRouter()


class BatchItemIn(BaseModel):
    position: int = Field(ge=0)
    sha256: str = Field(min_length=64, max_length=64)
    filename: str = Field(min_length=1, max_length=1024)
    size_bytes: int = Field(ge=0)

    @field_validator("sha256")
    @classmethod
    def _hex(cls, v: str) -> str:
        v = v.lower()
        if any(c not in "0123456789abcdef" for c in v):
            raise ValueError("must be a hex SHA-256 digest")
        return v


class BatchCreateIn(BaseModel):
    client_batch_key: str = Field(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    items: List[BatchItemIn] = Field(min_length=1)


@router.post("", status_code=status.HTTP_201_CREATED)
def create_batch(body: BatchCreateIn, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    svc.purge_expired_batches(db)
    batch, created = svc.create_batch(db, current_user.user_id, body.client_batch_key,
                                      [i.model_dump() for i in body.items])
    detail = svc.batch_detail(db, batch)
    return detail if created else JSONResponse(status_code=status.HTTP_200_OK, content=detail)


@router.get("")
def list_batches(status_filter: str = Query("open", alias="status", pattern="^(open|all)$"),
                 labeling: Optional[str] = Query(None, pattern="^pending$"),
                 limit: int = Query(20, ge=1, le=100),
                 current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    svc.purge_expired_batches(db)
    if labeling:
        # Batches with uploaded images still to label, whatever their upload status (A8).
        batches = []
        for b in svc.list_batches(db, current_user.user_id, False, 100):
            summary = svc.labeling_summary(db, svc.get_owned_batch(db, current_user.user_id, b["batch_id"]))
            if summary["labelable_count"] and summary["labeled_count"] < summary["labelable_count"]:
                b["labeling"] = {k: summary[k] for k in ("labelable_count", "labeled_count", "first_pending_image_id")}
                batches.append(b)
        batches = batches[:limit]
        return {"batches": batches, "count": len(batches)}
    batches = svc.list_batches(db, current_user.user_id, status_filter == "open", limit)
    return {"batches": batches, "count": len(batches)}


@router.get("/{batch_id}")
def get_batch(batch_id: str, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return svc.batch_detail(db, svc.get_owned_batch(db, current_user.user_id, batch_id))


@router.post("/{batch_id}/close")
def close_batch(batch_id: str, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return svc.batch_detail(db, svc.close_batch(db, current_user.user_id, batch_id))


@router.get("/{batch_id}/labeling")
def batch_labeling(batch_id: str, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return svc.labeling_summary(db, svc.get_owned_batch(db, current_user.user_id, batch_id))


@router.get("/{batch_id}/images/{image_id}/annotations")
def batch_image_annotations(batch_id: str, image_id: str, current_user: User = Depends(get_current_user),
                            db: Session = Depends(get_db)):
    from app.models.annotation import Annotation
    from app.routes.annotation import _annotation_to_dict

    image = svc.owned_batch_image(db, current_user.user_id, batch_id, image_id)
    annotations = (db.query(Annotation).filter(Annotation.image_id == image.image_id)
                   .order_by(Annotation.annotated_at, Annotation.annotation_id).all())
    return {"annotations": [_annotation_to_dict(a) for a in annotations], "count": len(annotations)}
