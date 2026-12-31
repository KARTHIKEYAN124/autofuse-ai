"""Hardware-aware CUDA/Triton execution with small NumPy CPU fallback."""

from __future__ import annotations

import statistics
import time
from typing import Any, Literal

import numpy as np

from app.execution.cuda_backend import cuda_status, execute_cuda
from app.execution.triton_backend import execute_triton, triton_status

Backend = Literal["auto", "cpu", "cuda", "triton"]
GPU_OPERATIONS = {"matmul", "add", "subtract", "multiply", "relu", "absolute", "fused_add_multiply_relu"}


def gpu_capabilities() -> dict[str, Any]:
    return {
        "cuda": cuda_status(),
        "triton": triton_status(),
        "cpu_fallback": True,
        "supported_operations": sorted(GPU_OPERATIONS),
        "runtime_verification": "pending" if not cuda_status()["available"] and not triton_status()["available"] else "available",
    }


def run_gpu_benchmark(
    operation: str,
    size: int,
    backend: Backend,
    block_size: int,
    repetitions: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    if operation not in GPU_OPERATIONS:
        raise ValueError(f"Unsupported operation: {operation}.")
    if not 1 <= repetitions <= 10:
        raise ValueError("repetitions must be between 1 and 10.")
    if backend not in {"auto", "cpu", "cuda", "triton"}:
        raise ValueError(f"Unsupported backend: {backend}.")
    inputs = _make_inputs(operation, size)
    requested_backend = backend
    cuda = cuda_status()
    triton = triton_status()
    if backend == "auto":
        backend = "cuda" if cuda["available"] else "triton" if triton["available"] else "cpu"
    if backend == "cuda" and not cuda["available"]:
        raise RuntimeError("CUDA is unavailable. Use backend='cpu' or backend='auto' for CPU fallback.")
    if backend == "triton" and not triton["available"]:
        raise RuntimeError("Triton is unavailable. Use backend='cpu' or backend='auto' for CPU fallback.")
    expected = _reference(operation, inputs)
    if backend == "cpu":
        call = lambda: _reference(operation, inputs)
    elif backend == "cuda":
        call = lambda: execute_cuda(operation, inputs, block_size)
    else:
        call = lambda: execute_triton(operation, inputs, block_size)
    samples = []
    output = None
    for _ in range(repetitions):
        started = time.perf_counter()
        output = call()
        samples.append(time.perf_counter() - started)
    np.testing.assert_allclose(output, expected, rtol=1e-4, atol=1e-4)
    return {
        "operation": operation,
        "requested_backend": requested_backend,
        "backend": backend,
        "fallback_used": backend == "cpu",
        "input_shape": list(inputs[0].shape),
        "block_size": block_size,
        "repetitions": repetitions,
        "seed": seed,
        "samples_seconds": samples,
        "median_seconds": statistics.median(samples),
        "min_seconds": min(samples),
        "max_seconds": max(samples),
        "numerically_validated": True,
        "timing_scope": "Wall-clock dispatch plus device synchronization for GPU; CPU NumPy reference for fallback.",
        "runtime_verification": "cpu_verified" if backend == "cpu" else "gpu_verified",
    }


def _make_inputs(operation: str, size: int) -> tuple[np.ndarray, ...]:
    if operation == "matmul":
        if not 1 <= size <= 512:
            raise ValueError("matmul size must be between 1 and 512.")
        rng = np.random.default_rng(42)
        return (
            rng.standard_normal((size, size), dtype=np.float32),
            rng.standard_normal((size, size), dtype=np.float32),
        )
    if not 1 <= size <= 1_000_000:
        raise ValueError("Elementwise size must be between 1 and 1,000,000.")
    values = np.linspace(-2, 2, size, dtype=np.float32)
    if operation in {"add", "subtract", "multiply", "fused_add_multiply_relu"}:
        return (values, values[::-1].copy(), values / 4 + 1) if operation == "fused_add_multiply_relu" else (values, values[::-1].copy())
    return (values,)


def _reference(operation: str, inputs: tuple[np.ndarray, ...]) -> np.ndarray:
    if operation == "matmul":
        return np.matmul(*inputs)
    if operation == "add":
        return np.add(*inputs)
    if operation == "subtract":
        return np.subtract(*inputs)
    if operation == "multiply":
        return np.multiply(*inputs)
    if operation == "relu":
        return np.maximum(inputs[0], 0)
    if operation == "absolute":
        return np.absolute(inputs[0])
    return np.maximum((inputs[0] + inputs[1]) * inputs[2], 0)
