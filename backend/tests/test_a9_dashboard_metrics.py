"""
ZWM v1.1.0 Block A9 — user/admin dashboard labeling and training metrics.

Counts are derived from persisted lifecycle state: an image is labeled only when its
finalized label revision is current, trained only when it belongs to a snapshot whose
training job completed (distinct across cumulative snapshots), and every list/count is
owner-scoped for users and admin-only for the global view. Synthetic images only.
"""
import uuid
from io import BytesIO

import pytest
from sqlalchemy import text

from app.database import SessionLocal
from app.models.annotation import Annotation
from app.models.image import Image
from app.services import dashboard_metrics_service as dm
from app.services.training_dataset_service import annotation_fingerprint, get_training_progress
from test_a8_batch_labeling import RECT, _annotate, _batch, _finalize, _labeling
from test_a71_batch_upload import _new_user, _textured, active_category  # noqa: F401

ME = "/api/users/me"


@pytest.fixture()
def owner(client):
    return _new_user(client)


def _summary(client, auth):
    r = client.get(f"{ME}/labeling-summary", headers=auth["headers"])
    assert r.status_code == 200, r.text
    return r.json()


def _pending(client, auth, **params):
    r = client.get(f"{ME}/pending-images", headers=auth["headers"], params=params)
    assert r.status_code == 200, r.text
    return r.json()


def _batch_ids(client, auth, n=3):
    bid = _batch(client, auth, n=n)
    return bid, [i["image_id"] for i in _labeling(client, auth, bid)["items"]]


def _single(client, auth, seed):
    r = client.post("/api/images/upload", headers=auth["headers"],
                    files={"file": (f"single_{seed}.jpg", BytesIO(_textured(seed=seed)), "image/jpeg")})
    assert r.status_code == 201, r.text
    return r.json()["image_id"]


def _label(client, auth, image_id, cat, n=1):
    for _ in range(n):
        _annotate(client, auth, image_id, cat)
    return _finalize(client, auth, image_id)


def _set_status(image_id, status):
    s = SessionLocal()
    try:
        s.query(Image).filter(Image.image_id == image_id).update({"status": status})
        s.commit()
    finally:
        s.close()


_CREATED_SNAPSHOTS = []


def _snapshot(image_ids, job_status):
    """A locked snapshot of exactly these images with one training job in ``job_status``.

    Plain SQL (no ORM lifecycle events) and removed again after the test, so the
    synthetic milestones never leak into the milestone arithmetic of later suites.
    """
    s = SessionLocal()
    try:
        n = uuid.uuid4().int % 10 ** 8 + 10 ** 8
        sid = s.execute(text(
            "INSERT INTO training_snapshots (version, threshold, milestone_count, dataset_size, status, created_at)"
            " VALUES (:n, :size, :n, :size, 'locked', now()) RETURNING snapshot_id"),
            {"n": n, "size": len(image_ids)}).scalar()
        for pos, image_id in enumerate(image_ids):
            s.execute(text(
                "INSERT INTO training_snapshot_images (snapshot_id, image_id, position, training_sequence, split_type)"
                " VALUES (:sid, :img, :pos, :seq, 'train')"),
                {"sid": sid, "img": image_id, "pos": pos, "seq": n * 100 + pos})
        if job_status:
            s.execute(text(
                "INSERT INTO training_jobs (job_id, version, status, snapshot_id, trigger, created_at,"
                " dispatch_attempts, attempt_count) VALUES (:id, :v, :st, :sid, 'manual', now(), 0, 0)"),
                {"id": str(uuid.uuid4()), "v": f"a9-{n}", "st": job_status, "sid": sid})
        s.commit()
        _CREATED_SNAPSHOTS.append(sid)
        return sid
    finally:
        s.close()


@pytest.fixture(autouse=True)
def _remove_synthetic_snapshots():
    yield
    if not _CREATED_SNAPSHOTS:
        return
    s = SessionLocal()
    try:
        ids = {"ids": list(_CREATED_SNAPSHOTS)}
        s.execute(text("DELETE FROM training_jobs WHERE snapshot_id = ANY(:ids)"), ids)
        s.execute(text("DELETE FROM training_snapshot_images WHERE snapshot_id = ANY(:ids)"), ids)
        s.execute(text("DELETE FROM training_snapshots WHERE snapshot_id = ANY(:ids)"), ids)
        s.commit()
        _CREATED_SNAPSHOTS.clear()
    finally:
        s.close()


class TestUserCards:
    def test_user_without_images(self, client, owner):
        assert _summary(client, owner) == {"total_images": 0, "labeled_images": 0, "not_labeled_images": 0,
                                            "unavailable_images": 0, "awaiting_review_images": 0, "trained_images": 0}
        assert _pending(client, owner) == {"total": 0, "limit": 20, "offset": 0, "images": []}

    def test_three_uploaded_none_labeled(self, client, owner):
        bid, ids = _batch_ids(client, owner)
        s = _summary(client, owner)
        assert (s["total_images"], s["labeled_images"], s["not_labeled_images"], s["trained_images"]) == (3, 0, 3, 0)
        p = _pending(client, owner)
        assert p["total"] == 3 and {i["image_id"] for i in p["images"]} == set(ids)
        assert {i["batch_id"] for i in p["images"]} == {bid} and {i["label_state"] for i in p["images"]} == {"pending"}

    def test_one_labeled_with_several_annotations_counts_once(self, client, owner, active_category):
        _, ids = _batch_ids(client, owner)
        _label(client, owner, ids[0], active_category, n=3)
        s = _summary(client, owner)
        assert (s["total_images"], s["labeled_images"], s["not_labeled_images"]) == (3, 1, 2)
        assert {i["image_id"] for i in _pending(client, owner)["images"]} == set(ids[1:])

    def test_all_labeled(self, client, owner, active_category):
        _, ids = _batch_ids(client, owner)
        for image_id in ids:
            _label(client, owner, image_id, active_category)
        s = _summary(client, owner)
        assert (s["labeled_images"], s["not_labeled_images"], s["unavailable_images"]) == (3, 0, 0)
        assert _pending(client, owner)["total"] == 0

    def test_annotated_but_not_finalized_is_pending_in_progress(self, client, owner, active_category):
        _, ids = _batch_ids(client, owner, n=1)
        _annotate(client, owner, ids[0], active_category)
        assert _summary(client, owner)["labeled_images"] == 0
        assert _pending(client, owner)["images"][0]["label_state"] == "in_progress"

    def test_expired_and_rejected_are_unavailable_not_pending(self, client, owner):
        _, ids = _batch_ids(client, owner)
        _set_status(ids[0], "expired_cleaned")
        _set_status(ids[1], "rejected")
        s = _summary(client, owner)
        assert (s["total_images"], s["not_labeled_images"], s["unavailable_images"]) == (3, 1, 2)
        assert [i["image_id"] for i in _pending(client, owner)["images"]] == [ids[2]]

    def test_users_are_isolated(self, client, owner, active_category):
        _, mine = _batch_ids(client, owner, n=2)
        other = _new_user(client)
        _, theirs = _batch_ids(client, other, n=1)
        _label(client, other, theirs[0], active_category)
        assert _summary(client, owner)["total_images"] == 2 and _summary(client, owner)["labeled_images"] == 0
        assert _summary(client, other)["total_images"] == 1 and _summary(client, other)["labeled_images"] == 1
        assert {i["image_id"] for i in _pending(client, owner)["images"]} == set(mine)
        assert client.get(f"{ME}/images/{mine[0]}/annotations", headers=other["headers"]).status_code == 404

    def test_requires_authentication(self, client):
        assert client.get(f"{ME}/labeling-summary").status_code == 401
        assert client.get(f"{ME}/pending-images").status_code == 401


class TestReviewState:
    def test_ai_assisted_label_awaits_review_and_counts_labeled_until_changed(self, client, owner, active_category):
        _, ids = _batch_ids(client, owner, n=1)
        r = client.post("/api/annotations/", headers=owner["headers"], json={
            "image_id": ids[0], "annotation_type": "rectangle", "label_data": RECT, "category_id": active_category,
            "image_width": 800, "image_height": 600, "ai_generated": True})
        assert r.status_code == 201, r.text
        fin = _finalize(client, owner, ids[0])
        assert fin["awaiting_review"] is True and fin["training_eligible"] is False      # unreviewed
        s = _summary(client, owner)
        assert (s["labeled_images"], s["awaiting_review_images"], s["not_labeled_images"]) == (1, 1, 0)
        # the finalized revision no longer matches once the set changes -> pending again
        _annotate(client, owner, ids[0], active_category)
        s = _summary(client, owner)
        assert (s["labeled_images"], s["awaiting_review_images"], s["not_labeled_images"]) == (0, 0, 1)

    def test_fingerprint_matches_the_governance_fingerprint(self, client, owner, active_category):
        _, ids = _batch_ids(client, owner, n=1)
        _annotate(client, owner, ids[0], active_category)
        _annotate(client, owner, ids[0], active_category)
        s = SessionLocal()
        try:
            rows = s.query(Annotation).filter(Annotation.image_id == ids[0]).order_by(Annotation.annotation_id).all()
            assert dm._fingerprint(rows) == annotation_fingerprint(s, ids[0])
        finally:
            s.close()


class TestTrainedImages:
    def test_cumulative_snapshots_count_each_image_once(self, client, owner):
        _, ids = _batch_ids(client, owner)
        _snapshot(ids[:2], "completed")                 # V1
        _snapshot(ids, "completed")                     # V2 = V1 + 1 (cumulative)
        assert _summary(client, owner)["trained_images"] == 3

    def test_queued_running_failed_or_missing_jobs_do_not_count(self, client, owner):
        _, ids = _batch_ids(client, owner)
        _snapshot(ids[:1], "queued")
        _snapshot(ids[1:2], "failed")
        _snapshot(ids[2:], None)
        assert _summary(client, owner)["trained_images"] == 0
        _snapshot(ids[:1], "running")
        assert _summary(client, owner)["trained_images"] == 0
        _snapshot(ids[:1], "completed")
        assert _summary(client, owner)["trained_images"] == 1


class TestAdminOverview:
    def test_admin_only(self, client, owner, admin_auth):
        assert client.get("/api/admin/analytics/labeling").status_code == 401
        assert client.get("/api/admin/analytics/labeling", headers=owner["headers"]).status_code == 403
        assert client.get("/api/admin/analytics/labeling", headers=admin_auth["headers"]).status_code == 200

    def test_active_model_only_with_lifecycle_evidence(self, client, admin_auth):
        from app.models.training import ModelDeployment, ModelVersion
        body = client.get("/api/admin/analytics/labeling", headers=admin_auth["headers"]).json()
        s = SessionLocal()
        try:
            dep = s.query(ModelDeployment).filter(ModelDeployment.status == "active").count()
            cur = s.query(ModelVersion).filter(ModelVersion.is_current.is_(True)).count()
        finally:
            s.close()
        if not dep and not cur:
            assert body["active_model"] is None
        else:
            assert body["active_model"]["source"] == ("deployment" if dep else "model_version")
        _, ids = _batch_ids(client, _new_user(client), n=1)
        _snapshot(ids, "completed")                      # a trained milestone is not an activation
        assert client.get("/api/admin/analytics/labeling", headers=admin_auth["headers"]).json()["active_model"] \
            == body["active_model"]

    def test_global_cards_and_progress_match_the_lifecycle(self, client, owner, admin_auth, active_category):
        before = client.get("/api/admin/analytics/labeling", headers=admin_auth["headers"]).json()
        _, ids = _batch_ids(client, owner)
        _label(client, owner, ids[0], active_category, n=2)
        after = client.get("/api/admin/analytics/labeling", headers=admin_auth["headers"]).json()
        assert after["total_images"] - before["total_images"] == 3
        assert after["labeled_images"] - before["labeled_images"] == 1
        assert after["not_labeled_images"] - before["not_labeled_images"] == 2
        s = SessionLocal()
        try:
            progress = get_training_progress(s)
            assert dm.label_counts(s)["labeled_images"] == after["labeled_images"]
        finally:
            s.close()
        t = after["training"]
        assert t["threshold"] == progress["threshold"] and t["next_milestone"] == progress["next_milestone"]
        assert t["eligible_images"] == progress["total_training_eligible_images"]
        assert after["images_required_for_next_training"] == progress["remaining_to_next_milestone"]
        assert t["next_milestone"] == t["last_locked_milestone"] + t["threshold"]

    def test_failed_training_neither_counts_nor_moves_the_target(self, client, owner, admin_auth):
        _, ids = _batch_ids(client, owner, n=2)
        before = client.get("/api/admin/analytics/labeling", headers=admin_auth["headers"]).json()
        _snapshot(ids, "failed")
        after = client.get("/api/admin/analytics/labeling", headers=admin_auth["headers"]).json()
        assert after["trained_images"] == before["trained_images"]
        assert after["latest_job"]["status"] == "failed"
        assert after["last_trained_milestone"] == before["last_trained_milestone"]


class TestDashboardResume:
    def test_recent_submissions_carry_label_state_and_batch(self, client, owner, active_category):
        bid, ids = _batch_ids(client, owner, n=2)
        single = _single(client, owner, seed=91)
        _label(client, owner, ids[0], active_category)
        subs = {s["id"]: s for s in client.get(f"{ME}/dashboard", headers=owner["headers"]).json()["recent_submissions"]}
        assert subs[ids[0]]["label_state"] == "labeled" and subs[ids[0]]["batch_id"] == bid
        assert subs[ids[1]]["label_state"] == "pending" and subs[ids[1]]["batch_id"] == bid
        assert subs[single]["label_state"] == "pending" and subs[single]["batch_id"] is None
        assert {"status", "is_validated", "credits_awarded"} <= set(subs[single])      # existing fields kept

    def test_standalone_image_annotations_for_resume(self, client, owner, active_category):
        image_id = _single(client, owner, seed=92)
        _annotate(client, owner, image_id, active_category)
        r = client.get(f"{ME}/images/{image_id}/annotations", headers=owner["headers"])
        assert r.status_code == 200 and r.json()["count"] == 1
        assert r.json()["annotations"][0]["label_data_json"]["points"] == RECT["points"]

    def test_pending_pagination(self, client, owner):
        _batch_ids(client, owner, n=3)
        first, second = _pending(client, owner, limit=2, offset=0), _pending(client, owner, limit=2, offset=2)
        assert first["total"] == second["total"] == 3
        assert len(first["images"]) == 2 and len(second["images"]) == 1
        assert not {i["image_id"] for i in first["images"]} & {i["image_id"] for i in second["images"]}
