"""Deployment safeguards shared by execution endpoints."""

from __future__ import annotations

from app.core.config import get_settings


def validate_workload(operation: str, size: int, repetitions: int, threads: int = 1, budget: int = 1, *, pro: bool = False) -> None:
    settings = get_settings()
    if operation not in {"matmul", "add", "subtract", "multiply", "relu", "absolute", "reduce_sum", "fused_add_multiply_relu"}:
        raise ValueError("Unsupported workload operation.")
    limit = 1_000_000 if pro and operation == "add" else settings.max_workload_elements
    if size > limit:
        raise ValueError(f"Demo workload is limited to {limit} elements.")
    if repetitions > settings.max_repetitions:
        raise ValueError(f"At most {settings.max_repetitions} repetitions are allowed.")
    if threads > settings.max_threads:
        raise ValueError(f"At most {settings.max_threads} threads are allowed.")
    if budget > settings.max_tuning_budget:
        raise ValueError(f"At most {settings.max_tuning_budget} tuning evaluations are allowed.")
