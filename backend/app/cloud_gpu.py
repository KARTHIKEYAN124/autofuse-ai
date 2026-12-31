"""Vercel gateway to the dedicated, fixed-workload NVIDIA worker."""
import json
import os
from datetime import datetime, timezone
from typing import Literal
from urllib.request import Request as HTTPRequest, urlopen

from fastapi import APIRouter, HTTPException, Request

from app import billing, hosted

router = APIRouter(prefix="/cloud")


def enabled():
    return bool(os.getenv("AUTOFUSE_GPU_URL", "").startswith("https://")
                and os.getenv("AUTOFUSE_GPU_TOKEN")
                and (billing.live() or os.getenv("GPU_ALLOW_SANDBOX") == "1"))


@router.get("/status")
def status():
    return {"configured": enabled()}


@router.post("/{backend}")
def run(backend: Literal["cuda", "triton"], request: Request):
    if not enabled():
        raise HTTPException(503, "Cloud GPU is offline. WebGPU runs separately on your device.")
    if not billing.active(billing.session(request)):
        raise HTTPException(402, "Cloud execution requires Pro.")
    today = datetime.now(timezone.utc).date().isoformat()
    with hosted.cache() as redis:
        key = f"autofuse:gpu:daily:{today}"
        with redis.pipeline() as pipe:
            count, _ = pipe.incr(key).expire(key, 172800).execute()
        if count > 10:
            raise HTTPException(429, "Daily shared cloud GPU limit reached.")
    payload = json.dumps({"backend": backend, "token": os.environ["AUTOFUSE_GPU_TOKEN"]})
    call = HTTPRequest(os.environ["AUTOFUSE_GPU_URL"], data=payload.encode(),
                       headers={"Content-Type": "application/json"})
    try:
        with urlopen(call, timeout=145) as response:
            result = json.load(response)
        if (result["backend"] != backend or result["fallback_used"] is not False
                or result["numerically_validated"] is not True
                or not result["device"] or not 0 < result["median_seconds"] < 90):
            raise ValueError
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise HTTPException(502, "Cloud GPU did not return a verified measurement.") from error
    return result
