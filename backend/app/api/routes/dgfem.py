from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.dgfem.pipeline import benchmark_paper_baseline, paper_pipeline_report
from app.tuning.search import optimize_configuration

router = APIRouter(prefix="/dgfem", tags=["dgfem"])


class CompareRequest(BaseModel):
    degree: int = Field(ge=1, le=4)
    budget: int = Field(default=4, ge=1, le=16)
    top_k: int = Field(default=2, ge=1, le=16)
    max_threads: int = Field(default=4, ge=1, le=32)
    repetitions: int = Field(default=3, ge=1, le=10)


@router.get("/pipeline/{degree}")
def pipeline(degree: int) -> dict:
    try:
        return paper_pipeline_report(degree)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post("/wave/compare")
def compare_wave(request: CompareRequest) -> dict:
    try:
        paper = benchmark_paper_baseline(request.degree, request.repetitions)
        size = 2 * (request.degree + 1) ** 3
        ai = optimize_configuration(
            "matmul", min(size, 256), "ml_guided", request.budget, request.top_k,
            request.max_threads, request.repetitions, persist=False,
        )
        return {
            "paper_inspired": paper,
            "ai_guided": ai,
            "comparison": "Same CPU host, separate educational DG-FEM RHS and generic matmul workloads; not an apples-to-apples speedup claim.",
        }
    except (ValueError, RuntimeError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
