from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.core.config import get_settings
from app.graph.engine import ComputationalGraph, GraphValidationError, TensorSpec
from app.graph.optimizer import compare_execution, optimize_graph
from app.graph.parser import ExpressionError

router = APIRouter(prefix="/graphs", tags=["graphs"])


class TensorInput(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z_]\w*$", max_length=64)
    shape: tuple[int, ...] = Field(max_length=8)
    dtype: str = "float32"
    values: list[float] | None = None

    @field_validator("values")
    @classmethod
    def validate_values(cls, values: list[float] | None) -> list[float] | None:
        if values is not None and len(values) > 65_536:
            raise ValueError("Constant tensors are limited to 65,536 values.")
        return values


class GraphRequest(BaseModel):
    inputs: list[TensorInput] = Field(min_length=1, max_length=64)
    outputs: list[str] | None = Field(default=None, max_length=16)
    optimize: bool = True
    compare: bool = True
    repetitions: int = Field(default=3, ge=1, le=10)
    seed: int = 42
    expressions: list[str] = Field(min_length=1, max_length=128)

    @field_validator("expressions")
    @classmethod
    def expression_length(cls, expressions: list[str]) -> list[str]:
        if any(len(expression) > 512 for expression in expressions):
            raise ValueError("Expressions must not exceed 512 characters.")
        return expressions


class GraphData(BaseModel):
    nodes: list[dict]
    edges: list[dict]
    topological_order: list[str]
    total_flops: int
    input_bytes: int
    intermediate_and_output_bytes: int
    estimated_memory_bytes: int


class GraphResponse(GraphData):
    optimized: GraphData | None = None
    optimization: dict | None = None
    comparison: dict | None = None


@router.post("/analyze", response_model=GraphResponse)
def analyze_graph(request: GraphRequest) -> dict:
    if len(request.expressions) + len(request.inputs) > get_settings().max_graph_nodes:
        raise HTTPException(status_code=413, detail="Graph exceeds the configured node limit.")
    if any(__import__('math').prod(tensor.shape) > get_settings().max_workload_elements for tensor in request.inputs):
        raise HTTPException(status_code=413, detail="Tensor exceeds the configured demo workload limit.")
    if request.repetitions > get_settings().max_repetitions:
        raise HTTPException(status_code=422, detail="Too many benchmark repetitions.")
    try:
        graph = ComputationalGraph.from_expressions(
            [TensorSpec(tensor.name, tensor.shape, tensor.dtype, tensor.values) for tensor in request.inputs],
            request.expressions,
        )
        result = graph.to_dict()
        if request.optimize:
            optimized, report = optimize_graph(graph, request.outputs)
            result["optimized"] = optimized.to_dict()
            result["optimization"] = report
            if request.compare:
                result["comparison"] = compare_execution(
                    graph, optimized, report["outputs"], request.repetitions, request.seed
                )
        return result
    except (ExpressionError, GraphValidationError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
