from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.core.limits import validate_workload
from app.core.config import get_settings
from app.execution.benchmarks import Operation, capabilities, run_benchmark
from app.execution.gpu import Backend, gpu_capabilities, run_gpu_benchmark

router = APIRouter(prefix="/execution", tags=["execution"])


class GPUBenchmarkRequest(BaseModel):
    operation: str
    size: int = Field(gt=0, le=1_000_000)
    backend: Backend = "auto"
    block_size: int = Field(default=256, ge=1, le=1024)
    repetitions: int = Field(default=3, ge=1, le=10)
    seed: int = 42


@router.get("/gpu/capabilities")
def get_gpu_capabilities() -> dict:
    return {**gpu_capabilities(), "live_gpu_enabled": bool(get_settings().gpu_worker_url), "demo_mode": get_settings().demo_mode}


@router.post("/gpu/benchmark")
async def gpu_benchmark(request: GPUBenchmarkRequest) -> dict:
    try:
        validate_workload(request.operation, request.size, request.repetitions)
    except ValueError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    if request.backend in {"cuda", "triton"}:
        if not get_settings().gpu_worker_url:
            raise HTTPException(status_code=503, detail="Live GPU execution requires a connected GPU worker.")
        from app.execution.worker import dispatch_gpu_job
        try:
            return await dispatch_gpu_job(request.operation, request.size, request.backend, request.block_size, request.repetitions)
        except (ValueError, RuntimeError, TimeoutError) as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
    try:
        return run_gpu_benchmark(
            request.operation, request.size, request.backend, request.block_size,
            request.repetitions, request.seed,
        )
    except (ValueError, RuntimeError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


class BenchmarkRequest(BaseModel):
    operation: Operation
    size: int = Field(gt=0, le=1_000_000)
    thread_counts: list[int] = Field(default_factory=lambda: [1, 2], min_length=1, max_length=16)
    repetitions: int = Field(default=3, ge=1, le=10)
    seed: int = 42


@router.get("/capabilities")
def execution_capabilities() -> dict:
    return capabilities()


@router.post("/benchmark")
def benchmark(request: BenchmarkRequest) -> dict:
    try:
        validate_workload(request.operation, request.size, request.repetitions, max(request.thread_counts))
    except ValueError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    try:
        return run_benchmark(
            operation=request.operation,
            size=request.size,
            thread_counts=request.thread_counts,
            repetitions=request.repetitions,
            seed=request.seed,
        )
    except (ValueError, RuntimeError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
