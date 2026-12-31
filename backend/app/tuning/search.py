"""Budgeted search over real CPU/OpenMP configurations."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable
from typing import Any, Literal

import optuna
from app.execution.benchmarks import MAX_ELEMENTS
from app.tuning.dataset import append_observation, collect_observation
from app.tuning.features import extract_features
from app.tuning.model import PredictionModel, rank_candidates

Strategy = Literal["static", "random", "bayesian", "ml_guided"]
optuna.logging.set_verbosity(optuna.logging.WARNING)


def generate_configs(operation: str, size: int, max_threads: int, fusion: bool = True) -> list[dict[str, Any]]:
    if operation not in {"matmul", "add", "subtract", "multiply", "relu", "absolute", "reduce_sum"}:
        raise ValueError(f"Unsupported operation: {operation}.")
    if not 1 <= size <= MAX_ELEMENTS:
        raise ValueError("size is outside supported CPU workload limits.")
    if operation == "matmul" and size > 256:
        raise ValueError("matmul size is limited to 256 for small CPU tuning.")
    if not 1 <= max_threads <= 32:
        raise ValueError("max_threads must be between 1 and 32.")
    configs = []
    for threads in range(1, max_threads + 1):
        tile_size = min(size, 16) if operation == "matmul" else min(size, 256)
        configs.append({
            "operation": operation, "size": size, "shape": [size, size] if operation == "matmul" else [size],
            "backend": "cpu", "threads": threads, "tile_size": tile_size,
            "fusion_enabled": fusion and operation in {"add", "multiply", "relu"},
            "fused_operations": int(fusion and operation in {"add", "multiply", "relu"}),
            "flops": 2 * size**3 if operation == "matmul" else size,
            "input_bytes": (2 if operation in {"matmul", "add", "subtract", "multiply"} else 1) * size**2 * 8 if operation == "matmul" else size * 8,
            "intermediate_bytes": size**2 * 8 if operation == "matmul" else 0 if operation == "reduce_sum" else size * 8,
        })
    return configs


def optimize_configuration(
    operation: str,
    size: int,
    strategy: Strategy,
    budget: int = 4,
    top_k: int = 2,
    max_threads: int = 4,
    repetitions: int = 3,
    seed: int = 42,
    persist: bool = True,
) -> dict[str, Any]:
    if strategy not in {"static", "random", "bayesian", "ml_guided"}:
        raise ValueError(f"Unsupported strategy: {strategy}.")
    if not 1 <= budget <= 16 or not 1 <= top_k <= budget:
        raise ValueError("Use 1 <= top_k <= budget <= 16.")
    candidates = generate_configs(operation, size, max_threads)
    if strategy == "static":
        selected = [_static_candidate(candidates)]
    elif strategy == "random":
        selected = random.Random(seed).sample(candidates, min(budget, len(candidates)))
    elif strategy == "bayesian":
        selected = _bayesian_candidates(candidates, budget, seed, repetitions)
    else:
        model = PredictionModel.load()
        if not model.available:
            raise RuntimeError("ML-guided search requires an explicitly trained persisted XGBoost model.")
        scored = []
        for config in candidates:
            features = extract_features(config)
            scored.append({"config": config, "features": features})
        selected = [item["config"] for item in rank_candidates(scored, model)[:top_k]]
    observations = []
    for config in selected:
        observation = collect_observation(config, repetitions, seed)
        observations.append(observation)
        if persist:
            append_observation(observation)
    best = min(observations, key=lambda item: item["measurement"]["median_seconds"])
    return {
        "strategy": strategy,
        "operation": operation,
        "size": size,
        "budget": budget,
        "top_k": top_k,
        "evaluated": len(observations),
        "candidates": observations,
        "best_verified": best,
        "selection": "Minimum measured median time among numerically validated candidates; not model prediction.",
    }


def compare_strategies(
    operation: str,
    size: int,
    budget: int = 4,
    top_k: int = 2,
    max_threads: int = 4,
    repetitions: int = 3,
    seed: int = 42,
    persist: bool = True,
) -> dict[str, Any]:
    if not PredictionModel.load().available:
        raise RuntimeError("Strategy comparison requires an explicitly trained XGBoost model for ML-guided search.")
    return {
        "operation": operation, "size": size, "budget": budget, "repetitions": repetitions,
        "results": {strategy: optimize_configuration(operation, size, strategy, budget, top_k, max_threads, repetitions, seed, persist)
                    for strategy in ("static", "random", "bayesian", "ml_guided")},
        "note": "Small-budget measured comparison; not evidence of universal strategy superiority.",
    }


def _static_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    operation = candidates[0]["operation"]
    threads = 1 if operation == "matmul" else max(config["threads"] for config in candidates)
    return next(config for config in candidates if config["threads"] == threads)


def _bayesian_candidates(candidates: list[dict[str, Any]], budget: int, seed: int, repetitions: int) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    sampled: set[int] = set()
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=min(2, budget)))
    # A narrow discrete surrogate search; measured labels, never generated timings.
    for _ in range(min(budget, len(candidates))):
        trial = study.ask({"threads": optuna.distributions.IntDistribution(1, len(candidates))})
        threads = trial.params["threads"]
        config = candidates[threads - 1]
        if threads in sampled:
            remaining = [item for item in candidates if item["threads"] not in sampled]
            config = remaining[0]
            threads = config["threads"]
        sampled.add(threads)
        selected.append(config)
        observation = collect_observation(config, repetitions)
        study.tell(trial, observation["measurement"]["median_seconds"])
    return selected


def candidate_signature(config: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
