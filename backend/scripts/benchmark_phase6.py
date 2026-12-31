"""Controlled Phase 6 collection, training, and small measured comparison."""

import json
from pathlib import Path

from app.tuning.dataset import dataset_status
from app.tuning.model import train_model
from app.tuning.search import compare_strategies, generate_configs

if __name__ == "__main__":
    # Explicit script invocation authorizes this small real CPU collection/training run.
    from app.tuning.dataset import collect_observation, append_observation
    for operation, size in (("add", 4096), ("multiply", 16384), ("matmul", 64), ("reduce_sum", 65536)):
        for config in generate_configs(operation, size, 4):
            append_observation(collect_observation(config, repetitions=3))
    model = train_model(min_samples=12)
    comparison = compare_strategies("add", 65536, budget=4, top_k=2, max_threads=4, repetitions=3)
    output = {"dataset": dataset_status(), "model": model.metadata, "comparison": comparison}
    destination = Path(__file__).with_name("phase6_results.json")
    destination.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"model_evaluation": model.metadata["evaluation"], "dataset": dataset_status()}, indent=2))
    for strategy, result in comparison["results"].items():
        best = result["best_verified"]
        print(f"{strategy}: threads={best['config']['threads']}, median={best['measurement']['median_seconds'] * 1000:.3f}ms")
    print(f"Raw results: {destination}")
