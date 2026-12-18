"""
Request-body cap for upload endpoints (v1.1.0 Block A7.1).

Starlette parses multipart bodies before the route runs and spools file parts
to disk, so a per-file check inside the route alone cannot bound memory/disk
use.  This pure-ASGI middleware bounds the whole request body for the guarded
paths:

* a declared Content-Length above the cap is answered with 413 immediately,
  without reading the body;
* a body without (or with a lying) Content-Length is counted while it streams;
  once the cap is crossed no further bytes are passed on, and whatever response
  the application produces (FastAPI turns the aborted parse into a 400) is
  replaced by the same 413.
"""
import json

from app.logging_config import request_id_var


class RequestBodyTooLarge(Exception):
    """Raised from receive() once a guarded request body exceeds its cap."""


def _too_large_body(max_bytes: int) -> bytes:
    limit_mb = max_bytes / (1024 * 1024)
    return json.dumps({
        "success": False,
        "error": {
            "code": "PAYLOAD_TOO_LARGE",
            "message": f"Upload is too large. The maximum request size is {limit_mb:.0f} MB.",
            "request_id": request_id_var.get() or "N/A",
        },
    }).encode()


class UploadSizeLimitMiddleware:
    def __init__(self, app, paths, max_bytes_getter):
        self.app = app
        self.paths = frozenset(paths)
        # Read per request so tests (and runtime config changes) take effect.
        self.max_bytes_getter = max_bytes_getter

    async def _reject(self, send, max_bytes: int) -> None:
        body = _too_large_body(max_bytes)
        await send({
            "type": "http.response.start",
            "status": 413,
            "headers": [(b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode()),
                        (b"connection", b"close")],
        })
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "POST" or scope.get("path") not in self.paths:
            await self.app(scope, receive, send)
            return

        max_bytes = int(self.max_bytes_getter())
        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    declared = int(value)
                except ValueError:
                    declared = None
                if declared is None or declared > max_bytes:
                    await self._reject(send, max_bytes)
                    return

        state = {"received": 0, "exceeded": False, "response_started": False}

        async def limited_receive():
            if state["exceeded"]:
                raise RequestBodyTooLarge()
            message = await receive()
            if message["type"] == "http.request":
                state["received"] += len(message.get("body", b""))
                if state["received"] > max_bytes:
                    state["exceeded"] = True
                    raise RequestBodyTooLarge()
            return message

        async def guarded_send(message):
            if state["exceeded"]:
                # Replace whatever the app answered for the aborted body with one 413.
                if message["type"] == "http.response.start" and not state["response_started"]:
                    state["response_started"] = True
                    await self._reject(send, max_bytes)
                return
            if message["type"] == "http.response.start":
                state["response_started"] = True
            await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except RequestBodyTooLarge:
            if not state["response_started"]:
                state["response_started"] = True
                await self._reject(send, max_bytes)
