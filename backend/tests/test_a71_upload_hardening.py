"""
ZWM v1.1.0 Block A7.1 (Part 1) — hardening of POST /api/images/upload.

Covers the streaming per-file cap, the request-body cap (declared and chunked),
decoded-size limits, malformed images, cleanup after validation/AI/database
failures, the per-user rate limit, concurrency and path-free error messages.
Synthetic images only; the AI category check is stubbed (no YOLO load/inference).
"""
import os
import struct
import threading
import uuid
import zlib
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image as PILImage, ImageDraw

from app.config import settings
from app.database import SessionLocal
from app.main import app
from app.models.category import Category
from app.models.image import Image
from app.models.user import User
from app.routes import image as image_route

UPLOAD = "/api/images/upload"

# Keys of the v1.0/A6.3 success body: kept so existing clients stay compatible.
SUCCESS_KEYS = {"message", "image_id", "status", "validation", "validation_result", "validation_reason",
                "ai_predicted_category", "ai_confidence_score", "selected_category_id",
                "selected_category_name", "credits_awarded", "uploaded_at"}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _textured(size=(800, 600), fmt="JPEG", seed=7) -> bytes:
    import random
    rnd = random.Random(seed)
    img = PILImage.new("RGB", size, color=(90, 140, 190))
    draw = ImageDraw.Draw(img)
    for _ in range(300):
        draw.line([(rnd.randrange(size[0]), rnd.randrange(size[1])),
                   (rnd.randrange(size[0]), rnd.randrange(size[1]))],
                  fill=(rnd.randrange(256), rnd.randrange(256), rnd.randrange(256)), width=2)
    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _png_with_declared_size(width: int, height: int) -> bytes:
    """A small real PNG whose IHDR claims a huge size (decompression-bomb shape)."""
    data = bytearray(_textured((300, 300), "PNG"))
    ihdr = 8 + 8                                     # signature + (length, type)
    data[ihdr:ihdr + 8] = struct.pack(">II", width, height)
    crc = zlib.crc32(bytes(data[12:ihdr + 13])) & 0xFFFFFFFF
    data[ihdr + 13:ihdr + 17] = struct.pack(">I", crc)
    return bytes(data)


def _new_user(client):
    email = f"a71_{uuid.uuid4().hex[:10]}@example.com"
    client.post("/api/auth/register", json={"email": email, "password": "A71-Upload-Passw0rd!",
                                            "full_name": "A71 Uploader"})
    r = client.post("/api/auth/login", json={"email": email, "password": "A71-Upload-Passw0rd!"})
    assert r.status_code == 200, r.text
    body = r.json()
    return {"user_id": body["user_id"], "headers": {"Authorization": f"Bearer {body['access_token']}"}}


@pytest.fixture()
def uploader(client):
    return _new_user(client)


@pytest.fixture()
def lenient_client():
    """Returns 500 responses instead of re-raising server exceptions."""
    return TestClient(app, raise_server_exceptions=False)


def _post(client, auth, content: bytes, name="photo.jpg", ctype="image/jpeg", data=None):
    return client.post(UPLOAD, headers=auth["headers"], files={"file": (name, BytesIO(content), ctype)},
                       data=data or {})


def _temp_files(user_id):
    d = os.path.join(settings.UPLOAD_FOLDER, "temporary", user_id)
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


def _rows(user_id):
    s = SessionLocal()
    try:
        return s.query(Image).filter(Image.user_id == user_id).count()
    finally:
        s.close()


def _assert_nothing_stored(auth):
    assert _temp_files(auth["user_id"]) == []
    assert _rows(auth["user_id"]) == 0


def _assert_path_free(response):
    text = response.text
    for marker in (settings.UPLOAD_FOLDER, os.path.basename(settings.UPLOAD_FOLDER) + os.sep, "temporary",
                   ":\\", "Traceback", settings.DATABASE_URL.split("@")[-1]):
        assert marker not in text, (marker, text)


# ---------------------------------------------------------------------------
# behaviour that must not change
# ---------------------------------------------------------------------------

class TestCompatibility:
    def test_valid_upload_unchanged(self, client, uploader):
        r = _post(client, uploader, _textured())
        assert r.status_code == 201, r.text
        body = r.json()
        assert SUCCESS_KEYS <= set(body)
        assert body["status"] == "uploaded" and body["validation"]["valid"] is True
        assert body["credits_awarded"] == 0 and body["validation_result"] == "UNSPECIFIED_CATEGORY"
        assert _temp_files(uploader["user_id"]) == [body["image_id"] + ".jpg"]
        assert _rows(uploader["user_id"]) == 1

    @pytest.mark.parametrize("fmt,name,ctype", [("PNG", "p.png", "image/png"), ("WEBP", "w.webp", "image/webp")])
    def test_other_supported_formats(self, client, uploader, fmt, name, ctype):
        assert _post(client, uploader, _textured(fmt=fmt), name, ctype).status_code == 201

    def test_unauthenticated(self, client):
        r = client.post(UPLOAD, files={"file": ("a.jpg", BytesIO(_textured()), "image/jpeg")})
        assert r.status_code == 401
        assert r.headers.get("www-authenticate") == "Bearer"

    def test_unsupported_extension(self, client, uploader):
        r = _post(client, uploader, b"GIF89a....", "anim.gif", "image/gif")
        assert r.status_code == 400 and "not allowed" in r.json()["error"]["message"]
        _assert_nothing_stored(uploader)

    def test_long_extension_echo_is_truncated(self, client, uploader):
        r = _post(client, uploader, b"x", "a." + "x" * 200)
        assert r.status_code == 400
        assert "x" * 40 not in r.json()["error"]["message"]

    def test_unsupported_content_behind_allowed_extension(self, client, uploader):
        buf = BytesIO()
        PILImage.new("RGB", (400, 400)).save(buf, format="GIF")
        r = _post(client, uploader, buf.getvalue(), "fake.jpg")
        assert r.status_code == 400 and "Unsupported format" in r.json()["error"]["message"]
        _assert_nothing_stored(uploader)

    def test_too_small_image_rejected_and_cleaned(self, client, uploader):
        r = _post(client, uploader, _textured((100, 100)))
        assert r.status_code == 400 and "too low" in r.json()["error"]["message"]
        _assert_nothing_stored(uploader)


# ---------------------------------------------------------------------------
# size limits
# ---------------------------------------------------------------------------

class TestSizeLimits:
    def test_file_over_per_file_cap_streaming(self, client, uploader, monkeypatch):
        content = _textured() + os.urandom(200_000)          # still a decodable JPEG prefix
        monkeypatch.setattr(settings, "MAX_UPLOAD_FILE_BYTES", 100_000)
        r = _post(client, uploader, content)
        assert r.status_code == 413, r.text
        assert r.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"
        _assert_nothing_stored(uploader)
        _assert_path_free(r)

    def test_file_exactly_at_cap_is_accepted(self, client, uploader, monkeypatch):
        content = _textured()
        monkeypatch.setattr(settings, "MAX_UPLOAD_FILE_BYTES", len(content))
        assert _post(client, uploader, content).status_code == 201

    def test_declared_request_size_over_cap_rejected_before_route(self, client, uploader, monkeypatch):
        calls = []
        monkeypatch.setattr(image_route, "_save_upload_limited", lambda *a: calls.append(a))
        monkeypatch.setattr(settings, "MAX_UPLOAD_REQUEST_BYTES", 50_000)
        r = _post(client, uploader, os.urandom(120_000))
        assert r.status_code == 413 and r.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"
        assert calls == []                                      # the route never ran
        _assert_nothing_stored(uploader)

    def test_chunked_request_without_length_is_cut_off(self, client, uploader, monkeypatch):
        monkeypatch.setattr(settings, "MAX_UPLOAD_REQUEST_BYTES", 64 * 1024)
        boundary = "a71boundary"
        head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"big.jpg\"\r\n"
                f"Content-Type: image/jpeg\r\n\r\n").encode()
        sent = []

        def body():
            yield head
            for _ in range(64):                                 # 64 x 16 KiB = 1 MiB offered
                sent.append(1)
                yield b"\xff" * 16 * 1024
            yield f"\r\n--{boundary}--\r\n".encode()

        r = client.post(UPLOAD, headers={**uploader["headers"],
                                         "Content-Type": f"multipart/form-data; boundary={boundary}"},
                        content=body())
        assert "content-length" not in {k.lower() for k in r.request.headers}
        assert r.status_code == 413, r.text
        assert r.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"
        _assert_nothing_stored(uploader)

    def test_invalid_content_length_rejected(self, uploader):
        import asyncio
        from app.middleware.upload_size_limit import UploadSizeLimitMiddleware
        seen = []

        async def inner(scope, receive, send):
            seen.append(scope)

        async def run():
            mw = UploadSizeLimitMiddleware(inner, ["/api/images/upload"], lambda: 1000)
            out = []

            async def send(m):
                out.append(m)

            async def receive():
                return {"type": "http.request", "body": b"", "more_body": False}

            await mw({"type": "http", "method": "POST", "path": "/api/images/upload",
                      "headers": [(b"content-length", b"abc")]}, receive, send)
            return out

        out = asyncio.run(run())
        assert seen == [] and out[0]["status"] == 413

    def test_other_paths_are_not_capped(self, client, monkeypatch):
        monkeypatch.setattr(settings, "MAX_UPLOAD_REQUEST_BYTES", 10)
        r = client.post("/api/auth/login", json={"email": "nobody@example.com", "password": "x" * 40})
        assert r.status_code != 413


# ---------------------------------------------------------------------------
# decoded-size limits and malformed images
# ---------------------------------------------------------------------------

class TestDecodedLimitsAndMalformed:
    def test_pixel_limit(self, client, uploader, monkeypatch):
        monkeypatch.setattr(settings, "MAX_IMAGE_PIXELS", 400 * 400)
        r = _post(client, uploader, _textured((800, 600)))
        assert r.status_code == 400 and "too large" in r.json()["error"]["message"]
        _assert_nothing_stored(uploader)

    def test_side_limit(self, client, uploader, monkeypatch):
        monkeypatch.setattr(settings, "MAX_IMAGE_SIDE", 700)
        r = _post(client, uploader, _textured((800, 600)))
        assert r.status_code == 400 and "too large" in r.json()["error"]["message"]

    # 60000² trips Pillow's own guard while opening; 12000² passes it and is caught by our header check.
    @pytest.mark.parametrize("side", [60_000, 12_000])
    def test_declared_bomb_rejected_without_decoding(self, client, uploader, monkeypatch, side):
        from app.services import image_validator as iv
        decoded = []
        real_corrupted, real_blur = iv.check_corrupted, iv.check_blur
        monkeypatch.setattr(iv, "check_corrupted", lambda p: decoded.append("pil") or real_corrupted(p))
        monkeypatch.setattr(iv, "check_blur", lambda p: decoded.append("cv2") or real_blur(p))
        r = _post(client, uploader, _png_with_declared_size(side, side), "bomb.png", "image/png")
        assert r.status_code == 400 and "too large" in r.json()["error"]["message"]
        assert decoded == []
        _assert_nothing_stored(uploader)

    def test_truncated_jpeg_rejected(self, client, uploader):
        content = _textured()
        r = _post(client, uploader, content[: len(content) // 2])
        assert r.status_code == 400 and "corrupted" in r.json()["error"]["message"]
        _assert_nothing_stored(uploader)

    def test_random_bytes_rejected(self, client, uploader):
        r = _post(client, uploader, os.urandom(4096), "noise.png", "image/png")
        assert r.status_code == 400 and r.json()["error"]["message"] == "Invalid or unreadable image file"
        _assert_nothing_stored(uploader)
        _assert_path_free(r)

    def test_empty_file_rejected(self, client, uploader):
        r = _post(client, uploader, b"")
        assert r.status_code == 400
        _assert_nothing_stored(uploader)


# ---------------------------------------------------------------------------
# failure cleanup and error hygiene
# ---------------------------------------------------------------------------

class TestFailureCleanup:
    def test_database_failure_rolls_back_and_removes_file(self, lenient_client, uploader, monkeypatch):
        from sqlalchemy.exc import OperationalError
        from sqlalchemy.orm import Session

        real_commit = Session.commit

        def failing_commit(self):
            if any(isinstance(o, Image) for o in self.new):
                raise OperationalError("INSERT INTO images", {}, Exception(
                    f"could not write to {settings.UPLOAD_FOLDER} at {settings.DATABASE_URL}"))
            return real_commit(self)

        monkeypatch.setattr(Session, "commit", failing_commit)
        r = _post(lenient_client, uploader, _textured())
        assert r.status_code == 500
        assert r.json()["error"]["message"] == "An unexpected error occurred."
        _assert_path_free(r)
        monkeypatch.setattr(Session, "commit", real_commit)
        _assert_nothing_stored(uploader)

    def test_ai_check_crash_removes_file(self, lenient_client, uploader, monkeypatch, active_category):
        def boom(path, name):
            raise RuntimeError(f"model failed reading {path}")
        monkeypatch.setattr(image_route, "validate_ai_category_match", boom)
        r = _post(lenient_client, uploader, _textured(), data={"selected_category_id": str(active_category)})
        assert r.status_code == 500
        _assert_path_free(r)
        _assert_nothing_stored(uploader)

    def test_inference_error_reason_has_no_exception_text(self, monkeypatch, tmp_path):
        from app.services import image_validator as iv
        from app.services import model_cache as mc

        class Model:
            names = {0: "plastic"}

            def __call__(self, path, verbose=False):
                raise RuntimeError(f"cannot open {path} with secret=abc")

        monkeypatch.setattr(mc.YOLOModelCache, "get_model_with_identity", lambda self: (Model(), None))
        p = tmp_path / "x.jpg"
        p.write_bytes(_textured())
        out = iv.validate_ai_category_match(str(p), "Plastic")
        assert "secret" not in out["reason"] and str(tmp_path) not in out["reason"]
        assert out["reason"].startswith("Inference processing error (RuntimeError)")

    def test_validation_error_messages_are_path_free(self, client, uploader):
        for content, name in ((os.urandom(100), "a.jpg"), (_textured((50, 50)), "b.jpg"),
                              (_textured()[:3000], "c.jpg")):
            r = _post(client, uploader, content, name)
            assert r.status_code == 400
            _assert_path_free(r)


# ---------------------------------------------------------------------------
# rate limiting
# ---------------------------------------------------------------------------

class TestRateLimit:
    def test_per_user_limit_with_retry_after(self, client, monkeypatch):
        monkeypatch.setattr(settings, "RATE_LIMIT_UPLOAD", "3/minute")
        a, b = _new_user(client), _new_user(client)
        assert [_post(client, a, _textured()).status_code for _ in range(3)] == [201, 201, 201]
        r = _post(client, a, _textured())
        assert r.status_code == 429
        assert r.json()["error"]["code"] == "TOO_MANY_REQUESTS"
        assert 1 <= int(r.headers["retry-after"]) <= 60
        assert _rows(a["user_id"]) == 3
        # another user (same client address, as behind the dev proxy) is unaffected
        assert _post(client, b, _textured()).status_code == 201

    def test_failed_attempts_count(self, client, uploader, monkeypatch):
        monkeypatch.setattr(settings, "RATE_LIMIT_UPLOAD", "2/minute")
        assert _post(client, uploader, os.urandom(50)).status_code == 400
        assert _post(client, uploader, os.urandom(50)).status_code == 400
        assert _post(client, uploader, _textured()).status_code == 429

    def test_unauthenticated_requests_do_not_consume_quota(self, client, uploader, monkeypatch):
        monkeypatch.setattr(settings, "RATE_LIMIT_UPLOAD", "1/minute")
        for _ in range(3):
            assert client.post(UPLOAD, files={"file": ("a.jpg", BytesIO(b"x"), "image/jpeg")}).status_code == 401
        assert _post(client, uploader, _textured()).status_code == 201


# ---------------------------------------------------------------------------
# concurrency
# ---------------------------------------------------------------------------

@pytest.fixture()
def active_category():
    s = SessionLocal()
    try:
        cat = Category(class_name=f"A71 Cat {uuid.uuid4().hex[:6]}", class_code=7100 + uuid.uuid4().int % 800,
                       description="synthetic", is_active=True)
        s.add(cat)
        s.commit()
        return cat.category_id
    finally:
        s.close()


def _parallel(n, fn):
    results, errors = [None] * n, []
    barrier = threading.Barrier(n)

    def run(i):
        try:
            barrier.wait()
            results[i] = fn(i)
        except Exception as exc:                                # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    assert not errors, errors
    return results


class TestConcurrency:
    def test_parallel_uploads_create_distinct_records_and_files(self, client, uploader):
        n = 8
        contents = [_textured(seed=i) for i in range(n)]
        responses = _parallel(n, lambda i: _post(TestClient(app), uploader, contents[i], f"p{i}.jpg"))
        assert [r.status_code for r in responses] == [201] * n
        ids = {r.json()["image_id"] for r in responses}
        assert len(ids) == n
        assert _rows(uploader["user_id"]) == n
        assert _temp_files(uploader["user_id"]) == sorted(i + ".jpg" for i in ids)

    def test_parallel_mixed_valid_and_invalid(self, client, uploader):
        n = 6
        payloads = [_textured(seed=i) if i % 2 == 0 else os.urandom(500) for i in range(n)]
        responses = _parallel(n, lambda i: _post(TestClient(app), uploader, payloads[i], f"m{i}.jpg"))
        assert [r.status_code for r in responses] == [201, 400] * 3
        assert _rows(uploader["user_id"]) == 3 and len(_temp_files(uploader["user_id"])) == 3

    def test_parallel_auto_accepted_credits_are_not_lost(self, client, uploader, monkeypatch, active_category):
        approved = {"predicted_category": "x", "confidence": 0.95, "validation_result": "AUTO_ACCEPTED",
                    "status": "approved", "reason": "stub", "is_validated": True}
        monkeypatch.setattr(image_route, "validate_ai_category_match", lambda p, n: dict(approved))
        n = 6
        responses = _parallel(n, lambda i: _post(TestClient(app), uploader, _textured(seed=40 + i), f"c{i}.jpg",
                                                 data={"selected_category_id": str(active_category)}))
        assert [r.status_code for r in responses] == [201] * n
        s = SessionLocal()
        try:
            user = s.query(User).filter(User.user_id == uploader["user_id"]).one()
            assert user.reward_points == 10 * n
            assert user.image_count == n
        finally:
            s.close()

    def test_parallel_requests_respect_the_rate_limit(self, client, uploader, monkeypatch):
        monkeypatch.setattr(settings, "RATE_LIMIT_UPLOAD", "4/minute")
        n = 8
        responses = _parallel(n, lambda i: _post(TestClient(app), uploader, _textured(seed=80 + i), f"r{i}.jpg"))
        codes = sorted(r.status_code for r in responses)
        assert codes == [201] * 4 + [429] * 4
        assert _rows(uploader["user_id"]) == 4
