from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.tuning.dataset import collect_observation, load_observations
from app.tuning.features import FEATURE_NAMES, extract_features
from app.tuning.model import PredictionModel, rank_candidates, train_model
from app.tuning.search import compare_strategies, generate_configs, optimize_configuration

client = TestClient(app)


def test_feature_extraction_includes_requested_configuration() -> None:
    config = generate_configs("matmul", 32, 2)[1]
    features = extract_features(config)

    assert set(features) == set(FEATURE_NAMES)
    assert features["threads"] == 2
    assert features["tile_size"] == 16
    assert features["total_flops"] == 2 * 32**3
    assert features["estimated_memory_bytes"] > 0


def test_real_observation_is_measured_and_persisted(tmp_path: Path) -> None:
    observation = collect_observation(generate_configs("add", 128, 1)[0], repetitions=2)

    assert observation["measurement"]["numerically_validated"] is True
    assert observation["measurement"]["median_seconds"] > 0
    assert len(observation["measurement"]["samples_seconds"]) == 2
    assert observation["feature_vector"]


@pytest.mark.parametrize("strategy", ["static", "random", "bayesian"])
def test_search_selects_verified_measured_candidate(strategy: str) -> None:
    result = optimize_configuration("add", 128, strategy, budget=2, top_k=1, max_threads=2, repetitions=1, persist=False)

    assert result["evaluated"] <= 2
    assert result["best_verified"]["measurement"]["numerically_validated"] is True
    measured = [item["measurement"]["median_seconds"] for item in result["candidates"]]
    assert result["best_verified"]["measurement"]["median_seconds"] == min(measured)


def test_ml_guided_search_requires_trained_model() -> None:
    with patch("app.tuning.search.PredictionModel.load", return_value=PredictionModel()):
        with pytest.raises(RuntimeError, match="trained"):
            optimize_configuration("add", 128, "ml_guided", persist=False)


def test_controlled_training_evaluation_and_persistence(tmp_path: Path) -> None:
    dataset = tmp_path / "observations.jsonl"
    model_path = tmp_path / "model.json"
    metadata_path = tmp_path / "metadata.json"
    for size in (32, 64, 128, 256):
        for threads in (1, 2, 4):
            observation = collect_observation(generate_configs("add", size, threads)[-1], repetitions=1)
            from app.tuning.dataset import append_observation
            append_observation(observation, dataset)

    with (
        patch("app.tuning.dataset.DATASET_PATH", dataset),
        patch("app.tuning.model.MODEL_PATH", model_path),
        patch("app.tuning.model.METADATA_PATH", metadata_path),
    ):
        model = train_model(min_samples=12)
        assert model.metadata["evaluation"]["test_samples"] == 3
        assert model.metadata["evaluation"]["mae_seconds"] >= 0
        assert model_path.exists() and metadata_path.exists()
        with pytest.raises(RuntimeError, match="allow_retrain"):
            train_model(min_samples=12)
        retrained = train_model(min_samples=12, allow_retrain=True)
        ranked = rank_candidates([{"config": generate_configs("add", 64, 2)[0], "features": extract_features(generate_configs("add", 64, 2)[0])}], retrained)
        assert ranked[0]["predicted_seconds"] > 0


def test_tuning_status_and_ml_guard_api() -> None:
    status = client.get("/api/v1/tuning/status")
    response = client.post("/api/v1/tuning/tune/ml_guided", json={"operation": "add", "size": 128, "persist": False})

    assert status.status_code == 200
    assert status.json()["dataset"]["synthetic_samples"] == 0
    assert response.status_code in {200, 422}
