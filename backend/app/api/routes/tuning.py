from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.core.limits import validate_workload
from app.tuning.dataset import collect_dataset, dataset_status, load_observations
from app.tuning.features import hardware_metadata
from app.tuning.model import model_status, train_model
from app.tuning.search import Strategy, compare_strategies, generate_configs, optimize_configuration

router = APIRouter(prefix="/tuning", tags=["tuning"])


class TuneRequest(BaseModel):
    operation: str
    size: int = Field(gt=0, le=1_000_000)
    budget: int = Field(default=4, ge=1, le=16)
    top_k: int = Field(default=2, ge=1, le=16)
    max_threads: int = Field(default=4, ge=1, le=32)
    repetitions: int = Field(default=3, ge=1, le=10)
    seed: int = 42
    persist: bool = True


class CompareRequest(TuneRequest):
    pass


class TrainRequest(BaseModel):
    min_samples: int = Field(default=12, ge=4, le=10000)
    test_fraction: float = Field(default=0.25, ge=0.1, le=0.5)
    allow_retrain: bool = False


class CollectRequest(BaseModel):
    operation: str
    size: int = Field(gt=0, le=1_000_000)
    max_threads: int = Field(default=4, ge=1, le=32)
    repetitions: int = Field(default=3, ge=1, le=10)
    seed: int = 42


@router.get("/status")
def tuning_status() -> dict:
    return {"dataset": dataset_status(), "model": model_status(), "hardware": hardware_metadata()}


@router.get("/history")
def experiment_history(limit: int = Query(default=30, ge=1, le=100)) -> dict:
    records = load_observations()
    return {"observations": list(reversed(records[-limit:])), "total": len(records)}


@router.post("/collect")
def collect(request: CollectRequest) -> dict:
    try:
        validate_workload(request.operation, request.size, request.repetitions, request.max_threads)
        configs = generate_configs(request.operation, request.size, request.max_threads)
        observations = collect_dataset(configs, request.repetitions, request.seed)
        return {"observations": len(observations), "dataset": dataset_status()}
    except (ValueError, RuntimeError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post("/tune/{strategy}")
def tune(strategy: Strategy, request: TuneRequest) -> dict:
    return run_tuning(strategy, request)


def run_tuning(strategy: Strategy, request: TuneRequest, *, pro: bool = False) -> dict:
    try:
        validate_workload(request.operation, request.size, request.repetitions, request.max_threads, request.budget, pro=pro)
        return optimize_configuration(
            request.operation, request.size, strategy, request.budget, request.top_k,
            request.max_threads, request.repetitions, request.seed, request.persist,
        )
    except (ValueError, RuntimeError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post("/compare")
def compare(request: CompareRequest) -> dict:
    try:
        validate_workload(request.operation, request.size, request.repetitions, request.max_threads, request.budget)
        return compare_strategies(
            request.operation, request.size, request.budget, request.top_k,
            request.max_threads, request.repetitions, request.seed, request.persist,
        )
    except (ValueError, RuntimeError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post("/train")
def train(request: TrainRequest) -> dict:
    try:
        model = train_model(request.min_samples, request.test_fraction, allow_retrain=request.allow_retrain)
        return {"trained": True, "model": model.metadata}
    except (ValueError, RuntimeError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
