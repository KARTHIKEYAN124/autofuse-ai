"""Optional isolated GPU worker protocol using Redis lists and bounded payloads."""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from typing import Any

import numpy as np
from redis.asyncio import Redis

from app.core.config import get_settings

QUEUE_NAME = "autofuse:gpu:jobs"


async def dispatch_gpu_job(operation: str, size: int, backend: str, block_size: int, repetitions: int) -> dict[str, Any]:
    settings = get_settings()
    if not settings.gpu_worker_url:
        raise RuntimeError("No GPU worker is connected.")
    if not settings.gpu_worker_token:
        raise RuntimeError("GPU worker token is not configured.")
    redis = Redis.from_url(settings.redis_url, socket_timeout=5, socket_connect_timeout=5)
    job_id = str(uuid.uuid4())
    try:
        await redis.rpush(QUEUE_NAME, json.dumps({
            "id": job_id, "operation": operation, "size": size, "backend": backend,
            "block_size": block_size, "repetitions": repetitions, "token": settings.gpu_worker_token,
        }))
        deadline = asyncio.get_running_loop().time() + settings.request_timeout_seconds
        while asyncio.get_running_loop().time() < deadline:
            result = await redis.get(f"autofuse:gpu:result:{job_id}")
            if result:
                return json.loads(result)
            await asyncio.sleep(0.05)
        raise TimeoutError("GPU worker did not return a result before the deadline.")
    finally:
        await redis.aclose()


async def gpu_worker_loop() -> None:
    settings = get_settings()
    if not settings.gpu_worker_url or not settings.gpu_worker_token:
        raise RuntimeError("Set GPU_WORKER_URL and GPU_WORKER_TOKEN before starting the worker.")
    redis = Redis.from_url(settings.redis_url)
    from app.execution.gpu import run_gpu_benchmark
    while True:
        _, payload = await redis.blpop(QUEUE_NAME)
        job = json.loads(payload)
        try:
            if job["token"] != settings.gpu_worker_token:
                raise PermissionError("Invalid worker token.")
            result = run_gpu_benchmark(job["operation"], job["size"], job["backend"], job["block_size"], job["repetitions"])
        except Exception as error:
            result = {"error": str(error)}
        await redis.set(f"autofuse:gpu:result:{job['id']}", json.dumps(result), ex=300)


if __name__ == "__main__":
    asyncio.run(gpu_worker_loop())
