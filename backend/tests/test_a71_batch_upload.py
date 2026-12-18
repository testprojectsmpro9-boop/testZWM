"""
ZWM v1.1.0 Block A7.1 Part 2 — persistent multi-image upload batches.

Ownership, ordering, partial success, idempotent and concurrent retries, SHA-256
verification of reselected files, atomic image + item commits, cleanup after
failures, refresh recovery, expiry/removal and retention (which must never touch
images). Synthetic images only; no YOLO load or inference.
"""
import hashlib
import os
import uuid
from datetime import datetime, timedelta, timezone
from io import BytesIO

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.database import SessionLocal
from app.main import app
from app.models.image import Image
from app.models.upload_batch import UploadBatch, UploadBatchItem
from app.models.user import User
from app.routes import image as image_route
from test_a71_upload_hardening import _new_user, _parallel, _rows, _temp_files, _textured, active_category  # noqa: F401

BATCHES = "/api/upload-batches"
UPLOAD = "/api/images/upload"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _key() -> str:
    return uuid.uuid4().hex


def _create(client, auth, files, key=None, expect=201):
    body = {"client_batch_key": key or _key(),
            "items": [{"position": i, "sha256": _sha(c), "filename": f"img_{i}.jpg", "size_bytes": len(c)}
                      for i, c in enumerate(files)]}
    r = client.post(BATCHES, headers=auth["headers"], json=body)
    assert r.status_code == expect, r.text
    return r.json()


def _up(client, auth, batch_id, position, content, name=None, data=None):
    form = {"batch_id": batch_id, "batch_position": str(position), **(data or {})}
    return client.post(UPLOAD, headers=auth["headers"], data=form,
                       files={"file": (name or f"img_{position}.jpg", BytesIO(content), "image/jpeg")})


def _detail(client, auth, batch_id):
    r = client.get(f"{BATCHES}/{batch_id}", headers=auth["headers"])
    assert r.status_code == 200, r.text
    return r.json()


def _states(detail):
    return [i["state"] for i in detail["items"]]


@pytest.fixture()
def owner(client):
    return _new_user(client)


@pytest.fixture()
def lenient_client():
    return TestClient(app, raise_server_exceptions=False)


# ---------------------------------------------------------------------------
# creation and validation
# ---------------------------------------------------------------------------

class TestCreate:
    def test_create_returns_ordered_pending_items(self, client, owner):
        files = [_textured(seed=i) for i in range(3)]
        b = _create(client, owner, files)
        assert b["status"] == "open" and b["expected_count"] == 3
        assert [i["position"] for i in b["items"]] == [0, 1, 2]
        assert _states(b) == ["pending"] * 3
        assert [i["sha256"] for i in b["items"]] == [_sha(f) for f in files]
        assert b["counts"]["pending"] == 3

    def test_same_key_is_idempotent(self, client, owner):
        files = [_textured(seed=i) for i in range(2)]
        key = _key()
        a = _create(client, owner, files, key)
        b = _create(client, owner, files, key, expect=200)
        assert a["batch_id"] == b["batch_id"]
        s = SessionLocal()
        try:
            assert s.query(UploadBatch).filter(UploadBatch.user_id == owner["user_id"]).count() == 1
        finally:
            s.close()

    def test_same_key_with_other_files_conflicts(self, client, owner):
        key = _key()
        _create(client, owner, [_textured(seed=1)], key)
        _create(client, owner, [_textured(seed=2)], key, expect=409)

    def test_concurrent_creates_with_one_key_make_one_batch(self, client, owner):
        files = [_textured(seed=i) for i in range(2)]
        key = _key()
        body = {"client_batch_key": key,
                "items": [{"position": i, "sha256": _sha(c), "filename": "x.jpg", "size_bytes": len(c)}
                          for i, c in enumerate(files)]}
        rs = _parallel(6, lambda i: TestClient(app).post(BATCHES, headers=owner["headers"], json=body))
        assert sorted(r.status_code for r in rs).count(201) == 1
        assert {r.json()["batch_id"] for r in rs if r.status_code in (200, 201)} and \
               len({r.json()["batch_id"] for r in rs}) == 1

    def test_max_files(self, client, owner, monkeypatch):
        monkeypatch.setattr(settings, "MAX_UPLOAD_BATCH_FILES", 3)
        _create(client, owner, [_textured(seed=i) for i in range(4)], expect=422)
        _create(client, owner, [_textured(seed=i) for i in range(3)], expect=201)

    def test_default_max_is_50(self):
        assert settings.MAX_UPLOAD_BATCH_FILES == 50

    @pytest.mark.parametrize("positions", [[0, 0], [1, 2], [0, 2]])
    def test_positions_must_be_contiguous(self, client, owner, positions):
        c = _textured()
        body = {"client_batch_key": _key(), "items": [
            {"position": p, "sha256": _sha(c), "filename": "a.jpg", "size_bytes": len(c)} for p in positions]}
        assert client.post(BATCHES, headers=owner["headers"], json=body).status_code == 422

    @pytest.mark.parametrize("bad", [{"sha256": "z" * 64}, {"sha256": "ab"}, {"position": -1}, {"size_bytes": -5}])
    def test_item_validation(self, client, owner, bad):
        c = _textured()
        item = {"position": 0, "sha256": _sha(c), "filename": "a.jpg", "size_bytes": len(c), **bad}
        r = client.post(BATCHES, headers=owner["headers"], json={"client_batch_key": _key(), "items": [item]})
        assert r.status_code == 422

    def test_open_batch_cap(self, client, owner, monkeypatch):
        monkeypatch.setattr(settings, "MAX_OPEN_UPLOAD_BATCHES", 2)
        _create(client, owner, [_textured(seed=1)])
        _create(client, owner, [_textured(seed=2)])
        _create(client, owner, [_textured(seed=3)], expect=409)

    def test_every_endpoint_requires_authentication(self, client, owner):
        b = _create(client, owner, [_textured()])
        assert client.post(BATCHES, json={"client_batch_key": _key(), "items": []}).status_code == 401
        assert client.get(BATCHES).status_code == 401
        assert client.get(f"{BATCHES}/{b['batch_id']}").status_code == 401
        assert client.post(f"{BATCHES}/{b['batch_id']}/close").status_code == 401
        r = client.post(UPLOAD, data={"batch_id": b["batch_id"], "batch_position": "0"},
                        files={"file": ("a.jpg", BytesIO(_textured()), "image/jpeg")})
        assert r.status_code == 401


# ---------------------------------------------------------------------------
# uploading into a batch
# ---------------------------------------------------------------------------

class TestUploadIntoBatch:
    def test_single_image_upload_is_unchanged(self, client, owner):
        r = client.post(UPLOAD, headers=owner["headers"],
                        files={"file": ("a.jpg", BytesIO(_textured()), "image/jpeg")})
        assert r.status_code == 201
        assert "batch" not in r.json() and "duplicate_retry" not in r.json()

    def test_all_succeed_in_order_and_batch_completes(self, client, owner):
        files = [_textured(seed=10 + i) for i in range(4)]
        b = _create(client, owner, files)
        ids = []
        for pos in (2, 0, 3, 1):                                    # any upload order
            r = _up(client, owner, b["batch_id"], pos, files[pos])
            assert r.status_code == 201, r.text
            assert r.json()["batch"]["position"] == pos
            ids.append((pos, r.json()["image_id"]))
        d = _detail(client, owner, b["batch_id"])
        assert d["status"] == "completed" and d["closed_at"]
        assert _states(d) == ["uploaded"] * 4
        assert [i["image_id"] for i in d["items"]] == [dict(ids)[p] for p in range(4)]
        assert _rows(owner["user_id"]) == 4 and len(_temp_files(owner["user_id"])) == 4

    def test_mixed_valid_and_invalid_partial_success(self, client, owner):
        files = [_textured(seed=1), _textured((100, 100), seed=2), os.urandom(300), _textured(seed=4)]
        b = _create(client, owner, files)
        codes = [_up(client, owner, b["batch_id"], i, f).status_code for i, f in enumerate(files)]
        assert codes == [201, 400, 400, 201]
        d = _detail(client, owner, b["batch_id"])
        assert _states(d) == ["uploaded", "failed", "failed", "uploaded"]
        assert d["items"][1]["error_code"] == "invalid_image" and "too low" in d["items"][1]["error_message"]
        assert d["items"][2]["error_message"] == "Invalid or unreadable image file"
        assert d["status"] == "open" and d["counts"] == {"pending": 0, "uploaded": 2, "failed": 2,
                                                        "expired": 0, "removed": 0}
        assert _rows(owner["user_id"]) == 2 and len(_temp_files(owner["user_id"])) == 2

    def test_duplicate_retry_returns_existing_image(self, client, owner):
        f = _textured(seed=5)
        b = _create(client, owner, [f])
        first = _up(client, owner, b["batch_id"], 0, f)
        again = _up(client, owner, b["batch_id"], 0, f)
        assert first.status_code == 201 and again.status_code == 200
        assert again.json()["image_id"] == first.json()["image_id"] and again.json()["duplicate_retry"] is True
        assert set(first.json()) - {"batch"} <= set(again.json())
        assert _rows(owner["user_id"]) == 1 and len(_temp_files(owner["user_id"])) == 1
        assert _detail(client, owner, b["batch_id"])["items"][0]["attempt_count"] == 1

    def test_concurrent_retries_of_one_position_create_one_image(self, client, owner):
        f = _textured(seed=6)
        b = _create(client, owner, [f])
        rs = _parallel(6, lambda i: _up(TestClient(app), owner, b["batch_id"], 0, f))
        codes = sorted(r.status_code for r in rs)
        assert codes == [200] * 5 + [201], codes
        assert len({r.json()["image_id"] for r in rs}) == 1
        assert _rows(owner["user_id"]) == 1 and len(_temp_files(owner["user_id"])) == 1

    def test_concurrent_positions_complete_the_batch_once(self, client, owner):
        files = [_textured(seed=20 + i) for i in range(8)]
        b = _create(client, owner, files)
        rs = _parallel(8, lambda i: _up(TestClient(app), owner, b["batch_id"], i, files[i]))
        assert [r.status_code for r in rs] == [201] * 8
        d = _detail(client, owner, b["batch_id"])
        assert d["status"] == "completed" and _states(d) == ["uploaded"] * 8
        assert len({i["image_id"] for i in d["items"]}) == 8

    def test_identical_content_at_two_positions_is_accepted(self, client, owner):
        f = _textured(seed=7)
        b = _create(client, owner, [f, f])
        r0, r1 = _up(client, owner, b["batch_id"], 0, f), _up(client, owner, b["batch_id"], 1, f)
        assert r0.status_code == 201 and r1.status_code == 201
        assert r0.json()["image_id"] != r1.json()["image_id"]
        assert _detail(client, owner, b["batch_id"])["status"] == "completed"

    def test_reselected_file_must_match_sha256(self, client, owner):
        b = _create(client, owner, [_textured(seed=8)])
        r = _up(client, owner, b["batch_id"], 0, _textured(seed=9))
        assert r.status_code == 409 and "does not match" in r.json()["error"]["message"]
        item = _detail(client, owner, b["batch_id"])["items"][0]
        assert item["state"] == "pending" and item["attempt_count"] == 0     # wrong file is not an attempt
        assert _rows(owner["user_id"]) == 0 and _temp_files(owner["user_id"]) == []

    def test_retry_after_failure_succeeds(self, lenient_client, client, owner, monkeypatch):
        from sqlalchemy.exc import OperationalError
        from app.services import upload_batch_service as svc
        f = _textured(seed=11)
        b = _create(client, owner, [f])
        real_mark = svc.mark_uploaded

        def mark_then_fail(db, item, image_id):
            real_mark(db, item, image_id)       # image row and item update are flushed ...
            raise OperationalError("COMMIT", {}, Exception("simulated database outage"))   # ... then the DB fails

        monkeypatch.setattr(svc, "mark_uploaded", mark_then_fail)
        r = _up(lenient_client, owner, b["batch_id"], 0, f)
        monkeypatch.setattr(svc, "mark_uploaded", real_mark)
        assert r.status_code == 500 and r.json()["error"]["message"] == "An unexpected error occurred."
        item = _detail(client, owner, b["batch_id"])["items"][0]
        assert item["state"] == "failed" and item["error_code"] == "server_error" and item["image_id"] is None
        assert _rows(owner["user_id"]) == 0 and _temp_files(owner["user_id"]) == []     # rolled back + cleaned
        r = _up(client, owner, b["batch_id"], 0, f)
        assert r.status_code == 201
        item = _detail(client, owner, b["batch_id"])["items"][0]
        assert item["state"] == "uploaded" and item["error_code"] is None and item["attempt_count"] == 2

    def test_ai_check_crash_rolls_back_and_cleans(self, lenient_client, client, owner, monkeypatch, active_category):
        f = _textured(seed=12)
        b = _create(client, owner, [f])
        monkeypatch.setattr(image_route, "validate_ai_category_match",
                            lambda p, n: (_ for _ in ()).throw(RuntimeError(f"bad {p}")))
        r = _up(lenient_client, owner, b["batch_id"], 0, f, data={"selected_category_id": str(active_category)})
        assert r.status_code == 500 and "temporary" not in r.text
        assert _detail(client, owner, b["batch_id"])["items"][0]["state"] == "failed"
        assert _rows(owner["user_id"]) == 0 and _temp_files(owner["user_id"]) == []

    def test_interrupted_upload_leaves_item_pending_and_retry_works(self, client, owner, monkeypatch):
        f = _textured(seed=13)
        b = _create(client, owner, [f])
        monkeypatch.setattr(settings, "MAX_UPLOAD_REQUEST_BYTES", 1000)      # request cut off before the route
        assert _up(client, owner, b["batch_id"], 0, f).status_code == 413
        monkeypatch.setattr(settings, "MAX_UPLOAD_REQUEST_BYTES", 11 * 1024 * 1024)
        assert _detail(client, owner, b["batch_id"])["items"][0]["state"] == "pending"
        assert _up(client, owner, b["batch_id"], 0, f).status_code == 201

    def test_per_file_cap_marks_item_failed(self, client, owner, monkeypatch):
        f = _textured(seed=14)
        b = _create(client, owner, [f])
        monkeypatch.setattr(settings, "MAX_UPLOAD_FILE_BYTES", 1000)
        assert _up(client, owner, b["batch_id"], 0, f).status_code == 413
        assert _detail(client, owner, b["batch_id"])["items"][0]["error_code"] == "too_large"

    def test_rate_limit_applies_and_keeps_item_pending(self, client, owner, monkeypatch):
        monkeypatch.setattr(settings, "RATE_LIMIT_UPLOAD", "2/minute")
        files = [_textured(seed=30 + i) for i in range(3)]
        b = _create(client, owner, files)
        codes = [_up(client, owner, b["batch_id"], i, f).status_code for i, f in enumerate(files)]
        assert codes == [201, 201, 429]
        assert _states(_detail(client, owner, b["batch_id"])) == ["uploaded", "uploaded", "pending"]

    def test_batch_fields_must_come_together(self, client, owner):
        r = client.post(UPLOAD, headers=owner["headers"], data={"batch_position": "0"},
                        files={"file": ("a.jpg", BytesIO(_textured()), "image/jpeg")})
        assert r.status_code == 422 and _rows(owner["user_id"]) == 0

    def test_unknown_position(self, client, owner):
        f = _textured()
        b = _create(client, owner, [f])
        assert _up(client, owner, b["batch_id"], 5, f).status_code == 404

    def test_credits_not_awarded_twice_on_retry(self, client, owner, monkeypatch, active_category):
        approved = {"predicted_category": "x", "confidence": 0.95, "validation_result": "AUTO_ACCEPTED",
                    "status": "approved", "reason": "stub", "is_validated": True}
        monkeypatch.setattr(image_route, "validate_ai_category_match", lambda p, n: dict(approved))
        f = _textured(seed=15)
        b = _create(client, owner, [f])
        data = {"selected_category_id": str(active_category)}
        assert _up(client, owner, b["batch_id"], 0, f, data=data).status_code == 201
        assert _up(client, owner, b["batch_id"], 0, f, data=data).status_code == 200
        s = SessionLocal()
        try:
            assert s.query(User).filter(User.user_id == owner["user_id"]).one().reward_points == 10
        finally:
            s.close()


# ---------------------------------------------------------------------------
# ownership
# ---------------------------------------------------------------------------

class TestOwnership:
    def test_other_users_cannot_see_or_use_a_batch(self, client, owner):
        intruder = _new_user(client)
        f = _textured(seed=16)
        b = _create(client, owner, [f])
        assert client.get(f"{BATCHES}/{b['batch_id']}", headers=intruder["headers"]).status_code == 404
        assert client.post(f"{BATCHES}/{b['batch_id']}/close", headers=intruder["headers"]).status_code == 404
        assert client.get(BATCHES, headers=intruder["headers"]).json()["count"] == 0
        assert _up(client, intruder, b["batch_id"], 0, f).status_code == 404
        assert _rows(intruder["user_id"]) == 0 and _temp_files(intruder["user_id"]) == []
        assert _states(_detail(client, owner, b["batch_id"])) == ["pending"]

    def test_unknown_batch_is_404(self, client, owner):
        assert client.get(f"{BATCHES}/{uuid.uuid4()}", headers=owner["headers"]).status_code == 404


# ---------------------------------------------------------------------------
# recovery, closing, expiry and retention
# ---------------------------------------------------------------------------

class TestRecoveryAndLifecycle:
    def test_refresh_or_new_login_recovers_unfinished_batch(self, client):
        email, password = f"a71r_{uuid.uuid4().hex[:8]}@example.com", "A71-Recover-Passw0rd!"
        client.post("/api/auth/register", json={"email": email, "password": password, "full_name": "R"})

        def login():
            body = client.post("/api/auth/login", json={"email": email, "password": password}).json()
            return {"user_id": body["user_id"], "headers": {"Authorization": f"Bearer {body['access_token']}"}}

        owner = login()
        files = [_textured(seed=40 + i) for i in range(3)]
        b = _create(client, owner, files)
        first_id = _up(client, owner, b["batch_id"], 0, files[0]).json()["image_id"]
        # browser state is gone (refresh / new device); a new login finds the batch on the server
        owner = login()
        listing = client.get(BATCHES, headers=owner["headers"]).json()
        mine = [x for x in listing["batches"] if x["batch_id"] == b["batch_id"]][0]
        assert mine["counts"]["uploaded"] == 1 and mine["counts"]["pending"] == 2 and "items" not in mine
        d = _detail(client, owner, b["batch_id"])
        assert d["items"][0]["image_id"] == first_id
        # resume: reselect the remaining files (matched by SHA-256) and finish
        for i in (1, 2):
            assert _up(client, owner, b["batch_id"], i, files[i]).status_code == 201
        assert _detail(client, owner, b["batch_id"])["status"] == "completed"
        assert all(x["batch_id"] != b["batch_id"]
                   for x in client.get(BATCHES, headers=owner["headers"]).json()["batches"])
        assert any(x["batch_id"] == b["batch_id"]
                   for x in client.get(f"{BATCHES}?status=all", headers=owner["headers"]).json()["batches"])

    def test_close_with_pending_abandons_and_blocks_new_uploads(self, client, owner):
        files = [_textured(seed=50), _textured(seed=51)]
        b = _create(client, owner, files)
        assert _up(client, owner, b["batch_id"], 0, files[0]).status_code == 201
        closed = client.post(f"{BATCHES}/{b['batch_id']}/close", headers=owner["headers"]).json()
        assert closed["status"] == "abandoned"
        again = client.post(f"{BATCHES}/{b['batch_id']}/close", headers=owner["headers"]).json()
        assert again["status"] == "abandoned"                             # idempotent
        assert _up(client, owner, b["batch_id"], 1, files[1]).status_code == 409
        assert _up(client, owner, b["batch_id"], 0, files[0]).status_code == 200     # retry still idempotent
        assert _rows(owner["user_id"]) == 1

    def test_removed_image_is_reported(self, client, owner):
        f = _textured(seed=52)
        b = _create(client, owner, [f])
        image_id = _up(client, owner, b["batch_id"], 0, f).json()["image_id"]
        assert client.delete(f"/api/images/{image_id}", headers=owner["headers"]).status_code == 200
        item = _detail(client, owner, b["batch_id"])["items"][0]
        assert item["state"] == "removed" and item["image_id"] is None
        assert _up(client, owner, b["batch_id"], 0, f).status_code == 409

    def test_expired_image_is_reported(self, client, owner):
        from app.services.lifecycle_service import run_cleanup
        f = _textured(seed=53)
        b = _create(client, owner, [f])
        image_id = _up(client, owner, b["batch_id"], 0, f).json()["image_id"]
        s = SessionLocal()
        try:
            img = s.query(Image).filter(Image.image_id == image_id).one()
            img.temporary_expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
            s.commit()
            run_cleanup(s)
        finally:
            s.close()
        item = _detail(client, owner, b["batch_id"])["items"][0]
        assert item["state"] == "expired" and item["image_status"] == "expired_cleaned"

    def test_expired_batch_is_hidden_and_purged_without_touching_images(self, client, owner):
        files = [_textured(seed=54), _textured(seed=55)]
        b = _create(client, owner, files)
        temp_id = _up(client, owner, b["batch_id"], 0, files[0]).json()["image_id"]
        perm_id = _up(client, owner, b["batch_id"], 1, files[1]).json()["image_id"]
        # make the second image a permanent dataset image with its file under permanent/
        perm_dir = os.path.join(settings.UPLOAD_FOLDER, "permanent", owner["user_id"])
        os.makedirs(perm_dir, exist_ok=True)
        perm_file = os.path.join(perm_dir, perm_id + ".jpg")
        with open(perm_file, "wb") as fh:
            fh.write(files[1])
        s = SessionLocal()
        try:
            img = s.query(Image).filter(Image.image_id == perm_id).one()
            img.status, img.permanent_s3_path = "permanent", perm_file
            s.query(UploadBatch).filter(UploadBatch.batch_id == b["batch_id"]).update(
                {"expires_at": datetime.now(timezone.utc) - timedelta(seconds=1)})
            s.commit()
        finally:
            s.close()
        assert client.get(f"{BATCHES}/{b['batch_id']}", headers=owner["headers"]).status_code == 404
        client.get(BATCHES, headers=owner["headers"])                       # triggers the purge
        s = SessionLocal()
        try:
            assert s.query(UploadBatch).filter(UploadBatch.batch_id == b["batch_id"]).count() == 0
            assert s.query(UploadBatchItem).filter(UploadBatchItem.batch_id == b["batch_id"]).count() == 0
            assert s.query(Image).filter(Image.image_id.in_([temp_id, perm_id])).count() == 2
        finally:
            s.close()
        assert os.path.isfile(perm_file)
        assert temp_id + ".jpg" in _temp_files(owner["user_id"])
