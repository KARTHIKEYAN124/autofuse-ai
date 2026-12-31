"""Deploy from backend/ with modal deploy modal_worker.py."""
import os
import secrets
from pathlib import Path

import modal

app = modal.App("autofuse-gpu")
source = Path(__file__).parent / "app" / "execution"
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .pip_install("numpy==2.4.2", "cupy-cuda12x==13.6.0", "torch==2.8.0", "triton==3.4.0")
    .add_local_dir(source, "/root/app/execution", ignore=["*.pyd", "*.dll", "__pycache__/**"])
)


@app.function(image=image, gpu="T4", max_containers=1, timeout=90, scaledown_window=10)
def benchmark(backend: str):
    import torch
    from app.execution.gpu import run_gpu_benchmark

    args = ("fused_add_multiply_relu", 65536, backend, 256)
    run_gpu_benchmark(*args, repetitions=1)
    result = run_gpu_benchmark(*args, repetitions=3)
    return {**result, "device": torch.cuda.get_device_name(0)}


@app.function(
    image=modal.Image.debian_slim().pip_install("fastapi[standard]"),
    secrets=[modal.Secret.from_name("autofuse-worker")],
    timeout=140, max_containers=1,
)
@modal.fastapi_endpoint(method="POST")
def dispatch(payload: dict):
    from fastapi import HTTPException

    token = payload.get("token")
    if not isinstance(token, str) or not secrets.compare_digest(token, os.environ["AUTOFUSE_GPU_TOKEN"]):
        raise HTTPException(403)
    if payload.get("backend") not in ("cuda", "triton"):
        raise HTTPException(422)
    return benchmark.remote(payload["backend"])
