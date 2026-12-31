"""Optional Triton backend; no Triton import occurs on CPU-only systems."""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np


def triton_status() -> dict[str, Any]:
    installed = importlib.util.find_spec("triton") is not None and importlib.util.find_spec("torch") is not None
    if not installed:
        return {"available": False, "runtime_installed": False, "reason": "Triton and PyTorch are not installed."}
    try:
        import torch
        available = torch.cuda.is_available()
        return {
            "available": available,
            "runtime_installed": True,
            "device": torch.cuda.get_device_name(0) if available else None,
            "reason": None if available else "PyTorch does not detect a compatible CUDA device.",
        }
    except Exception as error:
        return {"available": False, "runtime_installed": True, "reason": f"Triton initialization failed: {error}"}


def execute_triton(operation: str, inputs: tuple[np.ndarray, ...], block_size: int) -> np.ndarray:
    if not 1 <= block_size <= 1024 or block_size & (block_size - 1):
        raise ValueError("Triton block_size must be a power of two between 1 and 1024.")
    import torch
    import triton
    import triton.language as tl

    device_inputs = [torch.as_tensor(value, dtype=torch.float32, device="cuda") for value in inputs]
    if operation == "matmul":
        if block_size < 16 or block_size > 64:
            raise ValueError("Triton tiled matmul requires block_size 16, 32, or 64.")
        rows, inner = inputs[0].shape
        columns = inputs[1].shape[1]
        output = torch.empty((rows, columns), dtype=torch.float32, device="cuda")
        grid = (triton.cdiv(rows, block_size), triton.cdiv(columns, block_size))
        _triton_matmul()[grid](*device_inputs, output, rows, inner, columns,
                               device_inputs[0].stride(0), device_inputs[0].stride(1),
                               device_inputs[1].stride(0), device_inputs[1].stride(1),
                               output.stride(0), BLOCK=block_size)
    else:
        total = int(np.prod(inputs[0].shape))
        output = torch.empty_like(device_inputs[0])
        grid = (triton.cdiv(total, block_size),)
        if operation == "fused_add_multiply_relu":
            _triton_fused()[grid](*device_inputs, output, total, BLOCK=block_size)
        elif operation in {"add", "subtract", "multiply", "relu", "absolute"}:
            kernel = _triton_elementwise(operation)
            kernel_args = (*device_inputs, output) if len(device_inputs) == 2 else (device_inputs[0], device_inputs[0], output)
            kernel[grid](*kernel_args, total, BLOCK=block_size)
        else:
            raise ValueError(f"Unsupported Triton operation: {operation}.")
    torch.cuda.synchronize()
    return output.cpu().numpy()


def _triton_matmul():
    import triton
    import triton.language as tl

    @triton.jit
    def matmul_kernel(a, b, output, rows, inner, columns, a_stride, a_inner_stride,
                      b_stride, b_column_stride, output_stride, BLOCK: tl.constexpr):
        row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        accumulator = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
        for offset in range(0, inner, BLOCK):
            k = offset + tl.arange(0, BLOCK)
            left = tl.load(a + row[:, None] * a_stride + k[None, :] * a_inner_stride, mask=(row[:, None] < rows) & (k[None, :] < inner), other=0.0)
            right = tl.load(b + k[:, None] * b_stride + column[None, :] * b_column_stride, mask=(k[:, None] < inner) & (column[None, :] < columns), other=0.0)
            accumulator = tl.dot(left, right, accumulator)
        tl.store(output + row[:, None] * output_stride + column[None, :], accumulator,
                 mask=(row[:, None] < rows) & (column[None, :] < columns))

    return matmul_kernel


def _triton_elementwise(operation: str):
    import triton
    import triton.language as tl

    @triton.jit
    def elementwise_kernel(a, b, output, size, BLOCK: tl.constexpr, OP: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < size
        left = tl.load(a + offsets, mask=mask, other=0.0)
        right = tl.load(b + offsets, mask=mask, other=0.0)
        if OP == 0:
            value = left + right
        elif OP == 1:
            value = left - right
        elif OP == 2:
            value = left * right
        elif OP == 3:
            value = tl.maximum(left, 0.0)
        else:
            value = tl.abs(left)
        tl.store(output + offsets, value, mask=mask)

    code = {"add": 0, "subtract": 1, "multiply": 2, "relu": 3, "absolute": 4}[operation]
    def launch(grid):
        def invoke(*args, **kwargs):
            return elementwise_kernel[grid](*args, OP=code, **kwargs)
        return invoke
    return launch


def _triton_fused():
    import triton
    import triton.language as tl

    @triton.jit
    def fused_kernel(a, b, c, output, size, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < size
        left = tl.load(a + offsets, mask=mask, other=0.0)
        right = tl.load(b + offsets, mask=mask, other=0.0)
        scale = tl.load(c + offsets, mask=mask, other=0.0)
        tl.store(output + offsets, tl.maximum((left + right) * scale, 0.0), mask=mask)

    return fused_kernel
