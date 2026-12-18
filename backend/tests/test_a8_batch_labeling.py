"""
ZWM v1.1.0 Block A8 — batch labeling on top of the A7.1 upload batches.

Label progress is derived from persisted state only (annotations + the finalized,
current label revision), ownership is enforced on every batch/image request, failed
or expired uploads are excluded, upload completion never implies labeling
completion, and re-finalizing awards nothing twice. Synthetic images only.
"""
import pytest

from app.database import SessionLocal
from app.models.annotation import Annotation
from app.models.image import Image
from app.models.user import User
from test_a71_batch_upload import BATCHES, _create, _new_user, _textured, _up, active_category  # noqa: F401

RECT = {"points": [{"x": 100, "y": 100}, {"x": 400, "y": 350}]}


@pytest.fixture()
def owner(client):
    return _new_user(client)


def _batch(client, auth, n=3, upload=None):
    files = [_textured(seed=40 + i) for i in range(n)]
    b = _create(client, auth, files)
    for pos in (range(n) if upload is None else upload):
        r = _up(client, auth, b["batch_id"], pos, files[pos])
        assert r.status_code == 201, r.text
    return b["batch_id"]


def _labeling(client, auth, batch_id, expect=200):
    r = client.get(f"{BATCHES}/{batch_id}/labeling", headers=auth["headers"])
    assert r.status_code == expect, r.text
    return r.json()


def _annotate(client, auth, image_id, category_id):
    r = client.post("/api/annotations/", headers=auth["headers"], json={
        "image_id": image_id, "annotation_type": "rectangle", "label_data": RECT,
        "category_id": category_id, "image_width": 800, "image_height": 600})
    assert r.status_code == 201, r.text


def _finalize(client, auth, image_id):
    r = client.post(f"/api/annotations/image/{image_id}/finalize", headers=auth["headers"])
    assert r.status_code == 200, r.text
    return r.json()


def _points(user_id):
    s = SessionLocal()
    try:
        return s.query(User).filter(User.user_id == user_id).one().reward_points or 0
    finally:
        s.close()


class TestLabelingSummary:
    def test_new_batch_is_ordered_and_pending(self, client, owner):
        bid = _batch(client, owner)
        s = _labeling(client, owner, bid)
        assert [i["position"] for i in s["items"]] == [0, 1, 2]
        assert [i["label_state"] for i in s["items"]] == ["pending"] * 3
        assert s["labelable_count"] == 3 and s["labeled_count"] == 0
        assert s["first_pending_image_id"] == s["items"][0]["image_id"]
        assert s["status"] == "completed" and s["labeling_complete"] is False   # uploads done != labeled

    def test_progress_comes_from_persisted_state(self, client, owner, active_category):
        bid = _batch(client, owner)
        ids = [i["image_id"] for i in _labeling(client, owner, bid)["items"]]
        _annotate(client, owner, ids[0], active_category)
        assert [i["label_state"] for i in _labeling(client, owner, bid)["items"]] == ["in_progress", "pending", "pending"]
        _finalize(client, owner, ids[0])
        s = _labeling(client, owner, bid)
        assert [i["label_state"] for i in s["items"]] == ["labeled", "pending", "pending"]
        assert s["labeled_count"] == 1 and s["first_pending_image_id"] == ids[1]
        assert s["items"][0]["annotation_count"] == 1 and s["items"][0]["awaiting_review"] is False

    def test_complete_only_after_every_image_is_finalized(self, client, owner, active_category):
        bid = _batch(client, owner)
        ids = [i["image_id"] for i in _labeling(client, owner, bid)["items"]]
        for image_id in ids:
            assert _labeling(client, owner, bid)["labeling_complete"] is False
            _annotate(client, owner, image_id, active_category)
            _finalize(client, owner, image_id)
        s = _labeling(client, owner, bid)
        assert s["labeling_complete"] is True and s["labeled_count"] == 3 and s["first_pending_image_id"] is None

    def test_annotated_but_not_finalized_is_not_complete(self, client, owner, active_category):
        bid = _batch(client, owner, n=1)
        image_id = _labeling(client, owner, bid)["items"][0]["image_id"]
        _annotate(client, owner, image_id, active_category)
        s = _labeling(client, owner, bid)
        assert s["items"][0]["label_state"] == "in_progress" and s["labeling_complete"] is False


class TestUnavailableItems:
    def test_failed_and_pending_uploads_are_excluded(self, client, owner, active_category):
        files = [_textured(seed=60), b"not an image", _textured(seed=62)]
        b = _create(client, owner, files)
        bid = b["batch_id"]
        assert _up(client, owner, bid, 0, files[0]).status_code == 201
        assert _up(client, owner, bid, 1, files[1]).status_code in (400, 415, 422)
        s = _labeling(client, owner, bid)
        assert [i["label_state"] for i in s["items"]] == ["pending", "unavailable", "unavailable"]
        assert [i["upload_state"] for i in s["items"]] == ["uploaded", "failed", "pending"]
        assert s["labelable_count"] == 1
        image_id = s["items"][0]["image_id"]
        _annotate(client, owner, image_id, active_category)
        _finalize(client, owner, image_id)
        assert _labeling(client, owner, bid)["labeling_complete"] is False        # position 2 may still arrive
        client.post(f"{BATCHES}/{bid}/close", headers=owner["headers"])
        assert _labeling(client, owner, bid)["labeling_complete"] is True         # the rest was given up

    def test_expired_image_is_unavailable(self, client, owner):
        bid = _batch(client, owner, n=2)
        victim = _labeling(client, owner, bid)["items"][1]["image_id"]
        s = SessionLocal()
        try:
            s.query(Image).filter(Image.image_id == victim).update({"status": "expired_cleaned"})
            s.commit()
        finally:
            s.close()
        out = _labeling(client, owner, bid)
        assert out["items"][1]["label_state"] == "unavailable" and out["items"][1]["upload_state"] == "expired"
        assert out["labelable_count"] == 1


class TestOwnership:
    def test_other_user_gets_404_everywhere(self, client, owner, active_category):
        bid = _batch(client, owner, n=1)
        image_id = _labeling(client, owner, bid)["items"][0]["image_id"]
        _annotate(client, owner, image_id, active_category)
        other = _new_user(client)
        _labeling(client, other, bid, expect=404)
        r = client.get(f"{BATCHES}/{bid}/images/{image_id}/annotations", headers=other["headers"])
        assert r.status_code == 404
        listed = client.get(f"{BATCHES}?labeling=pending", headers=other["headers"]).json()
        assert listed["count"] == 0

    def test_annotations_only_for_images_of_that_batch(self, client, owner, active_category):
        bid = _batch(client, owner, n=1)
        other_bid = _batch(client, owner, n=1)
        foreign_image = _labeling(client, owner, other_bid)["items"][0]["image_id"]
        r = client.get(f"{BATCHES}/{bid}/images/{foreign_image}/annotations", headers=owner["headers"])
        assert r.status_code == 404

    def test_requires_authentication(self, client, owner):
        bid = _batch(client, owner, n=1)
        assert client.get(f"{BATCHES}/{bid}/labeling").status_code == 401


class TestImageFileCaching:
    def test_image_file_is_never_cacheable(self, client, owner):
        bid = _batch(client, owner, n=1)
        image_id = _labeling(client, owner, bid)["items"][0]["image_id"]
        r = client.get(f"/api/images/{image_id}/file", headers=owner["headers"])
        assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"
        assert r.headers["cache-control"] == "private, no-store"
        other = _new_user(client)
        assert client.get(f"/api/images/{image_id}/file", headers=other["headers"]).status_code == 403


class TestResumeAndIdempotency:
    def test_saved_annotations_are_returned_for_resume(self, client, owner, active_category):
        bid = _batch(client, owner, n=2)
        image_id = _labeling(client, owner, bid)["items"][0]["image_id"]
        _annotate(client, owner, image_id, active_category)
        _annotate(client, owner, image_id, active_category)
        r = client.get(f"{BATCHES}/{bid}/images/{image_id}/annotations", headers=owner["headers"])
        assert r.status_code == 200 and r.json()["count"] == 2
        a = r.json()["annotations"][0]
        assert a["annotation_type"] == "rectangle" and a["label_data_json"]["points"] == RECT["points"]
        assert a["category_id"] == active_category

    def test_labeling_pending_list_tracks_progress(self, client, owner, active_category):
        bid = _batch(client, owner, n=2)
        ids = [i["image_id"] for i in _labeling(client, owner, bid)["items"]]
        listed = client.get(f"{BATCHES}?labeling=pending", headers=owner["headers"]).json()["batches"]
        assert [b["batch_id"] for b in listed] == [bid]
        assert listed[0]["labeling"] == {"labelable_count": 2, "labeled_count": 0, "first_pending_image_id": ids[0]}
        for image_id in ids:
            _annotate(client, owner, image_id, active_category)
            _finalize(client, owner, image_id)
        assert client.get(f"{BATCHES}?labeling=pending", headers=owner["headers"]).json()["count"] == 0

    def test_refinalize_and_reload_change_nothing(self, client, owner, active_category):
        bid = _batch(client, owner, n=1)
        image_id = _labeling(client, owner, bid)["items"][0]["image_id"]
        _annotate(client, owner, image_id, active_category)
        _finalize(client, owner, image_id)
        points, before = _points(owner["user_id"]), _labeling(client, owner, bid)
        again = _finalize(client, owner, image_id)
        assert again["already_finalized"] is True
        assert _points(owner["user_id"]) == points
        assert _labeling(client, owner, bid) == before
        s = SessionLocal()
        try:
            assert s.query(Annotation).filter(Annotation.image_id == image_id).count() == 1
        finally:
            s.close()

    def test_finalized_image_rejects_new_annotations(self, client, owner, active_category):
        bid = _batch(client, owner, n=1)
        image_id = _labeling(client, owner, bid)["items"][0]["image_id"]
        _annotate(client, owner, image_id, active_category)
        _finalize(client, owner, image_id)
        r = client.post("/api/annotations/", headers=owner["headers"], json={
            "image_id": image_id, "annotation_type": "rectangle", "label_data": RECT,
            "category_id": active_category, "image_width": 800, "image_height": 600})
        assert r.status_code == 409          # A1/A6 governance: the frozen set is untouched
        assert _labeling(client, owner, bid)["items"][0]["label_state"] == "labeled"
