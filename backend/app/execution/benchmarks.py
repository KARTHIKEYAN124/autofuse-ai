"""Small, measured sequential and OpenMP CPU benchmarks."""

from __future__ import annotations

import gc
import os
import statistics
import time
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from app.execution import autofuse_cpu

Operation = Literal["matmul", "add", "subtract", "multiply", "relu", "absolute", "reduce_sum"]
Array = npt.NDArray[np.float64]
MAX_ELEMENTS = 1_000_000


def capabilities() -> dict[str, Any]:
    return {
        "openmp_enabled": autofuse_cpu.openmp_enabled(),
        "max_threads": autofuse_cpu.max_threads(),
        "available_operations": list(_NUMPY_OPERATIONS),
    }


def run_benchmark(
    operation: Operation,
    size: int,
    thread_counts: list[int],
    repetitions: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    if not 1 <= repetitions <= 10:
        raise ValueError("repetitions must be between 1 and 10.")
    if not thread_counts or any(threads < 1 for threads in thread_counts):
        raise ValueError("thread_counts must contain positive integers.")
    if len(thread_counts) > 16 or len(set(thread_counts)) != len(thread_counts):
        raise ValueError("thread_counts must contain at most 16 unique values.")
    if operation not in _NUMPY_OPERATIONS:
        raise ValueError(f"Unsupported operation: {operation}.")
    if not autofuse_cpu.openmp_enabled():
        raise RuntimeError("The C++ extension was built without OpenMP support.")

    inputs = _make_inputs(operation, size)
    expected = _NUMPY_OPERATIONS[operation](*inputs)
    results = []
    baseline_time: float | None = None
    for threads in thread_counts:
        parallel = threads > 1
        measured = _measure(
            lambda: _execute(operation, inputs, threads, parallel),
            expected,
            repetitions,
        )
        if threads == 1:
            baseline_time = measured["median_seconds"]
        if baseline_time is None:
            baseline_time = measured["median_seconds"]
        speedup = baseline_time / measured["median_seconds"]
        results.append({
            "execution": "openmp" if parallel else "sequential",
            "threads": threads,
            **measured,
            "speedup": speedup,
            "parallel_efficiency": speedup / threads,
        })
    return {
        "operation": operation,
        "input_shape": list(inputs[0].shape),
        "input_elements": int(inputs[0].size),
        "repetitions": repetitions,
        "seed": seed,
        "timing": "Median wall-clock kernel call; excludes input generation and NumPy validation.",
        "memory": "Process working-set delta (Windows) and tracked native output/partial buffers.",
        "results": results,
    }


def _make_inputs(operation: Operation, size: int) -> tuple[Array, ...]:
    if operation == "matmul":
        if not 1 <= size <= 256:
            raise ValueError("matmul size must be between 1 and 256.")
        values = np.arange(size * size, dtype=np.float64).reshape(size, size) / 1000.0
        return values, values.T.copy()
    if not 1 <= size <= MAX_ELEMENTS:
        raise ValueError(f"size must be between 1 and {MAX_ELEMENTS}.")
    values = np.arange(size, dtype=np.float64) / 1000.0 - 1.0
    if operation in {"add", "subtract", "multiply"}:
        return values, values[::-1].copy()
    return (values,)


def _execute(operation: Operation, inputs: tuple[Array, ...], threads: int, parallel: bool) -> Any:
    if operation in {"add", "subtract", "multiply", "matmul"}:
        return getattr(autofuse_cpu, operation)(*inputs, threads, parallel)
    return getattr(autofuse_cpu, operation)(inputs[0], threads, parallel)


def _measure(call: Callable[[], Any], expected: Any, repetitions: int) -> dict[str, Any]:
    gc.collect()
    before_memory = _process_memory_bytes()
    autofuse_cpu.reset_peak_memory()
    samples = []
    output = None
    for _ in range(repetitions):
        started = time.perf_counter()
        output = call()
        samples.append(time.perf_counter() - started)
    after_memory = _process_memory_bytes()
    np.testing.assert_allclose(output, expected, rtol=1e-12, atol=1e-12)
    memory = autofuse_cpu.memory_usage()
    return {
        "samples_seconds": samples,
        "median_seconds": statistics.median(samples),
        "min_seconds": min(samples),
        "max_seconds": max(samples),
        "memory": {
            "process_working_set_delta_bytes": (
                after_memory - before_memory if before_memory is not None else None
            ),
            "native_output_buffer_bytes": memory["current_bytes"],
            "native_peak_buffer_bytes": memory["peak_bytes"],
        },
        "numpy_validated": True,
    }


def _process_memory_bytes() -> int | None:
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    process = kernel32.GetCurrentProcess()
    if not psapi.GetProcessMemoryInfo(
        process, ctypes.byref(counters), counters.cb
    ):
        return None
    return int(counters.WorkingSetSize)


_NUMPY_OPERATIONS: dict[str, Callable[..., Any]] = {
    "matmul": np.matmul,
    "add": np.add,
    "subtract": np.subtract,
    "multiply": np.multiply,
    "relu": lambda value: np.maximum(value, 0),
    "absolute": np.absolute,
    "reduce_sum": np.sum,
}
