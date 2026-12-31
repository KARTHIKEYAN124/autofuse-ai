"""Controlled XGBoost training, evaluation, and model persistence."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb

from app.tuning.dataset import DATA_DIR, load_observations
from app.tuning.features import FEATURE_NAMES, feature_vector

MODEL_PATH = DATA_DIR / "kernel_model.json"
METADATA_PATH = DATA_DIR / "kernel_model.metadata.json"


class PredictionModel:
    def __init__(self, booster: xgb.Booster | None = None, metadata: dict[str, Any] | None = None):
        self.booster = booster
        self.metadata = metadata or {}

    @property
    def available(self) -> bool:
        return self.booster is not None

    def predict(self, features: dict[str, float]) -> float:
        if self.booster is None:
            raise RuntimeError("No trained XGBoost model is available.")
        matrix = xgb.DMatrix(np.asarray([feature_vector(features)], dtype=np.float32), feature_names=FEATURE_NAMES)
        return max(0.0, float(np.expm1(self.booster.predict(matrix)[0])))

    def save(self, path: Path | None = None, metadata_path: Path | None = None) -> None:
        if self.booster is None:
            raise RuntimeError("Cannot persist an untrained model.")
        self.booster.save_model(path or MODEL_PATH)
        (metadata_path or METADATA_PATH).write_text(json.dumps(self.metadata, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path | None = None, metadata_path: Path | None = None) -> "PredictionModel":
        model_path = path or MODEL_PATH
        metadata_file = metadata_path or METADATA_PATH
        if not model_path.exists() or not metadata_file.exists():
            return cls()
        booster = xgb.Booster()
        booster.load_model(model_path)
        return cls(booster, json.loads(metadata_file.read_text(encoding="utf-8")))


def train_model(
    min_samples: int = 12,
    test_fraction: float = 0.25,
    path: Path | None = None,
    allow_retrain: bool = False,
) -> PredictionModel:
    records = load_observations(path)
    if len(records) < min_samples:
        raise ValueError(f"At least {min_samples} real observations are required; found {len(records)}.")
    if PredictionModel.load().available and not allow_retrain:
        raise RuntimeError("A model already exists. Set allow_retrain=true to authorize retraining.")
    if not 0.1 <= test_fraction <= 0.5:
        raise ValueError("test_fraction must be between 0.1 and 0.5.")
    features = np.asarray([record["feature_vector"] for record in records], dtype=np.float32)
    targets = np.log1p([record["measurement"]["median_seconds"] for record in records])
    indices = np.arange(len(records))
    rng = np.random.default_rng(42)
    rng.shuffle(indices)
    test_count = max(1, int(len(records) * test_fraction))
    test_indices, train_indices = indices[:test_count], indices[test_count:]
    train = xgb.DMatrix(features[train_indices], label=targets[train_indices], feature_names=FEATURE_NAMES)
    test = xgb.DMatrix(features[test_indices], label=targets[test_indices], feature_names=FEATURE_NAMES)
    booster = xgb.train(
        {"objective": "reg:squarederror", "max_depth": 3, "eta": 0.08, "subsample": 0.9,
         "colsample_bytree": 0.9, "min_child_weight": 2, "nthread": 1, "seed": 42},
        train, num_boost_round=80, evals=[(train, "train"), (test, "validation")],
        early_stopping_rounds=12, verbose_eval=False,
    )
    predicted_log = booster.predict(test)
    predicted = np.expm1(predicted_log)
    actual = np.expm1(targets[test_indices])
    evaluation = {
        "train_samples": int(len(train_indices)),
        "test_samples": int(len(test_indices)),
        "rmse_seconds": float(np.sqrt(np.mean((predicted - actual) ** 2))),
        "mae_seconds": float(np.mean(np.abs(predicted - actual))),
        "mape_percent": float(np.mean(np.abs((predicted - actual) / np.maximum(actual, 1e-12))) * 100),
        "r2_log_seconds": float(1 - np.sum((predicted_log - targets[test_indices]) ** 2) /
                                max(np.sum((targets[test_indices] - np.mean(targets[test_indices])) ** 2), 1e-20)),
        "evaluation_split": "Random holdout from the real dataset; not an independent hardware benchmark.",
    }
    metadata = {
        "schema_version": 1,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "feature_names": FEATURE_NAMES,
        "model_type": "XGBoost regression on log1p(median_seconds)",
        "observations": len(records),
        "evaluation": evaluation,
        "training": {"max_depth": 3, "eta": 0.08, "nthread": 1, "seed": 42},
    }
    model = PredictionModel(booster, metadata)
    model.save()
    return model


def rank_candidates(configs: list[dict[str, Any]], model: PredictionModel | None = None) -> list[dict[str, Any]]:
    predictor = model or PredictionModel.load()
    return sorted(
        ({"config": config["config"], "features": config["features"], "predicted_seconds": predictor.predict(config["features"])} for config in configs),
        key=lambda candidate: candidate["predicted_seconds"],
    )


def model_status() -> dict[str, Any]:
    model = PredictionModel.load()
    return {"available": model.available, "path": str(MODEL_PATH), **model.metadata}
