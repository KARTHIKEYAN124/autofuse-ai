import numpy as np
import pytest

from app.graph.engine import ComputationalGraph, GraphValidationError, TensorSpec
from app.graph.optimizer import compare_execution, execute_graph, optimize_graph, plan_memory


def build_graph(expressions: list[str], constants: bool = False) -> ComputationalGraph:
    return ComputationalGraph.from_expressions(
        [
            TensorSpec("a", (3, 4), values=list(range(12)) if constants else None),
            TensorSpec("b", (3, 4), values=list(range(12, 24)) if constants else None),
            TensorSpec("c", (3, 4), values=list(range(24, 36)) if constants else None),
        ],
        expressions,
    )


def test_constant_folding_and_dead_code_elimination() -> None:
    graph = build_graph(["sum = add(a, b)", "scaled = multiply(sum, c)", "unused = relu(scaled)"], True)
    optimized, report = optimize_graph(graph, ["sum"])

    assert optimized.graph.nodes["sum"]["operation"] == "constant"
    assert "scaled" not in optimized.graph
    assert "unused" not in optimized.graph
    assert report["constant_folded"] == 3
    assert report["dead_nodes_eliminated"] == 2


def test_common_subexpression_elimination_retains_canonical_output() -> None:
    graph = build_graph(["first = add(a, b)", "second = add(b, a)", "output = relu(second)"])
    optimized, report = optimize_graph(graph, ["first", "output"])

    assert "first" in optimized.graph
    assert "second" not in optimized.graph
    assert list(optimized.graph.predecessors("output")) == ["first"]
    assert report["common_subexpressions_eliminated"] == 1


def test_elementwise_fusion_reduces_materialized_intermediates() -> None:
    graph = build_graph(["sum = add(a, b)", "scaled = multiply(sum, c)", "output = relu(scaled)"])
    optimized, report = optimize_graph(graph)

    assert optimized.graph.nodes["output"]["operation"] == "fused_elementwise"
    assert "sum" not in optimized.graph
    assert "scaled" not in optimized.graph
    assert report["fused_elementwise_nodes"] == 2
    assert report["intermediate_buffer_bytes_saved"] > 0


def test_requested_intermediate_prevents_unsafe_fusion() -> None:
    graph = build_graph(["sum = add(a, b)", "output = relu(sum)"])
    optimized, _ = optimize_graph(graph, ["sum", "output"])

    assert optimized.graph.nodes["sum"]["operation"] == "add"
    assert optimized.graph.nodes["output"]["operation"] == "relu"


def test_cse_preserves_duplicate_arguments_and_commutative_inputs() -> None:
    graph = build_graph([
        "first = add(a, b)",
        "second = add(b, a)",
        "duplicate = multiply(first, second)",
        "fused = relu(first)",
        "output = add(duplicate, fused)",
    ])
    optimized, report = optimize_graph(graph)
    values = {"a": np.arange(12, dtype=np.float32).reshape(3, 4)}
    values["b"] = values["a"] + 2
    values["c"] = values["a"] + 3

    np.testing.assert_allclose(
        execute_graph(graph, values)["output"], execute_graph(optimized, values)["output"]
    )
    assert report["common_subexpressions_eliminated"] == 1
    duplicate_step = next(
        step
        for step in optimized.graph.nodes["output"]["parameters"]["steps"]
        if step["output"] == "duplicate"
    )
    assert duplicate_step["inputs"] == ["first", "first"]


def test_fusion_preserves_duplicate_arguments_after_cse() -> None:
    graph = build_graph([
        "first = add(a, b)",
        "second = add(b, a)",
        "output = multiply(first, second)",
    ])
    optimized, _ = optimize_graph(graph)
    values = {
        "a": np.arange(12, dtype=np.float32).reshape(3, 4),
        "b": np.ones((3, 4), dtype=np.float32),
        "c": np.zeros((3, 4), dtype=np.float32),
    }

    np.testing.assert_allclose(
        execute_graph(graph, values)["output"], execute_graph(optimized, values)["output"]
    )
    assert optimized.graph.nodes["output"]["operation"] == "fused_elementwise"
    assert "second" not in optimized.graph


def test_requested_cse_output_is_neither_removed_nor_fused() -> None:
    graph = build_graph([
        "first = add(a, b)",
        "second = add(b, a)",
        "output = multiply(first, second)",
    ])
    optimized, _ = optimize_graph(graph, ["second", "output"])

    assert optimized.graph.nodes["second"]["operation"] == "add"
    assert "first" not in optimized.graph
    assert optimized.graph.nodes["output"]["operation"] == "multiply"


def test_memory_reuse_respects_lifetimes_and_outputs() -> None:
    graph = build_graph([
        "sum = add(a, b)", "activated = relu(sum)", "unused = multiply(a, c)", "output = multiply(activated, c)",
    ])
    plan = plan_memory(graph, ["output"])
    reused = [item for item in plan["allocations"] if item["reuses"]]

    assert reused
    assert any(item["tensor"] == "output" and item["reuses"] in {"sum", "unused"} for item in reused)


@pytest.mark.parametrize(
    "expressions",
    [
        ["sum = add(a, b)", "scaled = multiply(sum, c)", "output = relu(scaled)"],
        ["sum = add(a, b)", "activated = relu(sum)", "output = add(activated, c)"],
        ["sum = add(a, b)", "duplicate = add(a, b)", "output = multiply(sum, duplicate)"],
    ],
)
def test_optimized_execution_matches_unoptimized(expressions: list[str]) -> None:
    graph = build_graph(expressions)
    optimized, _ = optimize_graph(graph)

    comparison = compare_execution(graph, optimized, ["output"], repetitions=2)

    assert comparison["numerically_validated"]
    assert comparison["speedup"] > 0


def test_dependencies_and_outputs_are_validated() -> None:
    graph = build_graph(["output = relu(a)"])
    with pytest.raises(GraphValidationError, match="Unknown output"):
        optimize_graph(graph, ["missing"])
    optimized, _ = optimize_graph(graph)
    with pytest.raises(GraphValidationError, match="required output"):
        from app.graph.optimizer import _validate_optimized_dependencies
        optimized.graph.remove_node("output")
        _validate_optimized_dependencies(graph, optimized, {"output"})
