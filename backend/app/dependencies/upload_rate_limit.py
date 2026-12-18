"""
Per-user upload rate limit (v1.1.0 Block A7.1).

Keyed on the authenticated user id, not the client IP: behind the Vite dev
proxy, a Dev Tunnel or a shared NAT every request carries the same address, so
an IP key would make all users share one bucket.  Uses the same `limits`
library as the SlowAPI limiter in main.py (moving window, in-memory storage —
per process; a multi-worker deployment needs a shared storage backend).
"""
import math
import threading
import time
from functools import lru_cache

from fastapi import Depends, HTTPException, status
from limits import parse_many
from limits.storage import MemoryStorage
from limits.strategies import MovingWindowRateLimiter

from app.config import settings
from app.dependencies.auth import get_current_user
from app.models.user import User

_NAMESPACE = "image-upload"
_storage = MemoryStorage()
_strategy = MovingWindowRateLimiter(_storage)
# test-then-hit must be atomic, or concurrent requests could all pass the test.
_lock = threading.Lock()


@lru_cache(maxsize=8)
def _parsed(spec: str):
    return parse_many(spec)


def enforce_upload_rate_limit(current_user: User = Depends(get_current_user)) -> User:
    """Authenticate, then count one upload attempt for this user (429 when over the limit)."""
    items = _parsed(settings.RATE_LIMIT_UPLOAD)
    with _lock:
        for item in items:
            if not _strategy.test(item, _NAMESPACE, current_user.user_id):
                reset_at, _ = _strategy.get_window_stats(item, _NAMESPACE, current_user.user_id)
                retry_after = max(1, math.ceil(reset_at - time.time()))
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=f"Too many uploads. Please wait {retry_after} seconds and try again.",
                    headers={"Retry-After": str(retry_after)},
                )
        for item in items:
            _strategy.hit(item, _NAMESPACE, current_user.user_id)
    return current_user


def reset_upload_rate_limits() -> None:
    """Forget all counted uploads (used by the test suite between tests)."""
    _storage.reset()
