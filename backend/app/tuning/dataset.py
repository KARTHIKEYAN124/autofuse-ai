"""JSONL persistence containing only measured benchmark observations."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.execution.benchmarks import run_benchmark
from app.execution.gpu import run_gpu_benchmark
from app.tuning.features import extract_features, feature_vector, hardware_metadata

DATA_DIR = Path(os.environ.get("AUTOFUSE_DATA_DIR", Path(__file__).resolve().parents[2] / "data"))
DATASET_PATH = DATA_DIR / "benchmarks.jsonl"


def collect_observation(config: dict[str, Any], repetitions: int = 3, seed: int = 42) -> dict[str, Any]:
    backend = config.get("backend", "cpu")
    operation = config["operation"]
    if backend == "cpu":
        result = run_benchmark(operation, config["size"], [config["threads"]], repetitions, seed)
        measured = result["results"][0]
        samples = measured["samples_seconds"]
        median = measured["median_seconds"]
        memory = measured["memory"]
    else:
        result = run_gpu_benchmark(operation, config["size"], backend, config["tile_size"], repetitions, seed)
        samples = result["samples_seconds"]
        median = result["median_seconds"]
        memory = {"backend": backend}
    features = extract_features(config)
    return {
        "schema_version": 1,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "hardware": hardware_metadata(),
        "config": dict(config),
        "features": features,
        "feature_names": list(features),
        "feature_vector": feature_vector(features),
        "measurement": {
            "samples_seconds": samples,
            "median_seconds": median,
            "repetitions": repetitions,
            "seed": seed,
            "memory": memory,
            "numerically_validated": True,
        },
    }


def append_observation(observation: dict[str, Any], path: Path | None = None) -> Path:
    destination = path or DATASET_PATH
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    existing = destination.read_text(encoding="utf-8") if destination.exists() else ""
    temporary.write_text(existing + json.dumps(observation, separators=(",", ":")) + "\n", encoding="utf-8")
    os.replace(temporary, destination)
    return destination


def collect_dataset(configs: list[dict[str, Any]], repetitions: int = 3, seed: int = 42, path: Path | None = None) -> list[dict[str, Any]]:
    observations = [collect_observation(config, repetitions, seed) for config in configs]
    for observation in observations:
        append_observation(observation, path)
    return observations


def load_observations(path: Path | None = None) -> list[dict[str, Any]]:
    source = path or DATASET_PATH
    if not source.exists():
        return []
    observations = []
    with source.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                observation = json.loads(line)
                if observation["measurement"]["median_seconds"] <= 0 or not observation["measurement"]["numerically_validated"]:
                    raise ValueError("Invalid measured label")
                observations.append(observation)
            except (KeyError, ValueError, json.JSONDecodeError) as error:
                raise ValueError(f"Invalid benchmark record at line {line_number}: {error}") from error
    return observations


def dataset_status(path: Path | None = None) -> dict[str, Any]:
    records = load_observations(path)
    return {"path": str(path or DATASET_PATH), "observations": len(records), "synthetic_samples": 0}
