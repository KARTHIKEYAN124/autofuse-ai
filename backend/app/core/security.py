"""Small API-key authentication and in-memory per-process request limiting."""

from __future__ import annotations

import asyncio
import secrets
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

from app.core.config import get_settings

_attempts: dict[str, deque[float]] = defaultdict(deque)
_lock = asyncio.Lock()


async def authenticate(request: Request) -> None:
    settings = get_settings()
    if settings.api_key:
        supplied = request.headers.get("X-API-Key", "")
        if not secrets.compare_digest(supplied, settings.api_key):
            raise HTTPException(status_code=401, detail="A valid X-API-Key header is required.")
    key = request.client.host if request.client else "unknown"
    now = time.monotonic()
    async with _lock:
        attempts = _attempts[key]
        while attempts and now - attempts[0] > 60:
            attempts.popleft()
        if len(attempts) >= settings.rate_limit_per_minute:
            raise HTTPException(status_code=429, detail="Rate limit exceeded; retry later.")
        attempts.append(now)


async def check_payload(request: Request) -> None:
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > get_settings().max_request_bytes:
        raise HTTPException(status_code=413, detail="Request payload is too large.")
