"""Optional CUDA backend. Runtime imports are deliberately CPU-safe."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path
from typing import Any

import numpy as np

KERNEL_SOURCE = Path(__file__).with_name("cuda_kernels.cu")


def cuda_status() -> dict[str, Any]:
    available = importlib.util.find_spec("cupy") is not None
    compiler = shutil.which("nvcc")
    devices = []
    if available:
        try:
            import cupy as cp
            for index in range(cp.cuda.runtime.getDeviceCount()):
                properties = cp.cuda.runtime.getDeviceProperties(index)
                name = properties.get("name", b"unknown")
                devices.append({
                    "id": index,
                    "name": name.decode() if isinstance(name, bytes) else str(name),
                    "compute_capability": f"{properties['major']}.{properties['minor']}",
                    "total_memory_bytes": int(properties["totalGlobalMem"]),
                    "shared_memory_per_block_bytes": int(properties.get("sharedMemPerBlock", 0)),
                })
        except Exception as error:
            return {
                "available": False, "runtime_installed": True, "devices": [],
                "reason": f"CUDA initialization failed: {error}",
            }
    return {
        "available": bool(devices),
        "runtime_installed": available,
        "compiler": compiler,
        "devices": devices,
        "reason": None if devices else "CuPy or a compatible NVIDIA GPU is unavailable.",
    }


def cuda_available() -> bool:
    return cuda_status()["available"]


def execute_cuda(operation: str, inputs: tuple[np.ndarray, ...], block_size: int) -> np.ndarray:
    if operation not in {"matmul", "add", "subtract", "multiply", "relu", "absolute", "fused_add_multiply_relu"}:
        raise ValueError(f"Unsupported CUDA operation: {operation}.")
    if not 1 <= block_size <= 1024:
        raise ValueError("block_size must be between 1 and 1024.")
    import cupy as cp

    device_inputs = [cp.asarray(value, dtype=cp.float32) for value in inputs]
    if operation == "matmul":
        if block_size < 4 or block_size > 32:
            raise ValueError("CUDA tiled matmul requires block_size between 4 and 32.")
        output = cp.empty((inputs[0].shape[0], inputs[1].shape[1]), dtype=cp.float32)
        _tiled_matmul(block_size)(
            ((output.shape[1] + block_size - 1) // block_size,
             (output.shape[0] + block_size - 1) // block_size),
            (block_size, block_size),
            (*device_inputs, output, *inputs[0].shape, inputs[1].shape[1]),
        )
    else:
        total = int(np.prod(inputs[0].shape))
        output = cp.empty_like(device_inputs[0])
        blocks = (total + block_size - 1) // block_size
        if operation == "fused_add_multiply_relu":
            _fused_elementwise()((blocks,), (block_size,), (*device_inputs, output, total))
        else:
            _elementwise(operation)((blocks,), (block_size,), (*device_inputs, output, total))
    cp.cuda.runtime.deviceSynchronize()
    return cp.asnumpy(output)


def _tiled_matmul(block_size: int):
    import cupy as cp
    return cp.RawKernel(KERNEL_SOURCE.read_text(encoding="utf-8"), "tiled_matmul", options=("--std=c++14", f"-DBLOCK_SIZE={block_size}"))


def _elementwise(operation: str):
    import cupy as cp
    return cp.RawKernel(KERNEL_SOURCE.read_text(encoding="utf-8"), f"{operation}_kernel")


def _fused_elementwise():
    import cupy as cp
    return cp.RawKernel(KERNEL_SOURCE.read_text(encoding="utf-8"), "fused_add_multiply_relu_kernel")
