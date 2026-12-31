import pytest

from app.graph.engine import ComputationalGraph, GraphValidationError, TensorSpec
from app.graph.parser import ExpressionError, parse_expression


def build_graph(expressions: list[str]) -> ComputationalGraph:
    return ComputationalGraph.from_expressions(
        [
            TensorSpec("a", (2, 3)),
            TensorSpec("b", (3, 4)),
            TensorSpec("x", (4,)),
        ],
        expressions,
    )


def test_builds_dag_and_infers_matmul_shape_and_costs() -> None:
    graph = build_graph(["c = matmul(a, b)", "d = relu(c)"])

    assert graph.topological_order() == ["a", "b", "x", "c", "d"]
    assert graph.graph.nodes["c"]["shape"] == (2, 4)
    assert graph.graph.nodes["c"]["flops"] == 48
    assert graph.summary()["estimated_memory_bytes"] == 152
    assert graph.to_dict()["edges"] == [
        {"id": "a->c", "source": "a", "target": "c"},
        {"id": "b->c", "source": "b", "target": "c"},
        {"id": "c->d", "source": "c", "target": "d"},
    ]


@pytest.mark.parametrize(
    ("expression", "shape"),
    [
        ("y = add(c, x)", (2, 4)),
        ("y = multiply(c, x)", (2, 4)),
        ("y = reduce_sum(c, axis=0)", (4,)),
        ("y = reduce_mean(c, axis=(0, 1), keepdims=True)", (1, 1)),
        ("y = einsum('ij,jk->ik', a, b)", (2, 4)),
        ("y = einsum('ij->', a)", ()),
    ],
)
def test_supported_operations(expression: str, shape: tuple[int, ...]) -> None:
    graph = build_graph(["c = matmul(a, b)", expression])

    assert graph.graph.nodes["y"]["shape"] == shape


def test_reduction_and_einsum_cost_estimates() -> None:
    graph = build_graph([
        "c = matmul(a, b)",
        "total = reduce_sum(c)",
        "y = einsum('ij,jk->ik', a, b)",
    ])

    assert graph.graph.nodes["total"]["flops"] == 7
    assert graph.graph.nodes["y"]["flops"] == 48
    assert graph.summary()["total_flops"] == 103


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('echo unsafe')",
        "c = unknown(a)",
        "c = matmul(a, 3)",
        "c = matmul(a, b); relu(c)",
    ],
)
def test_restricted_parser_rejects_unsupported_syntax(expression: str) -> None:
    with pytest.raises(ExpressionError):
        parse_expression(expression)


def test_rejects_missing_dependency_and_overwrite() -> None:
    with pytest.raises(GraphValidationError, match="Unknown input"):
        ComputationalGraph().add_expression("c = relu(missing)")
    with pytest.raises(GraphValidationError, match="already defined"):
        build_graph(["a = relu(a)"])


@pytest.mark.parametrize(
    "expression",
    [
        "y = matmul(a, a)",
        "y = add(a, b)",
        "y = reduce_sum(a, axis=3)",
        "y = einsum('ik,jk->ij', a, b)",
    ],
)
def test_rejects_incompatible_shapes(expression: str) -> None:
    with pytest.raises(GraphValidationError):
        build_graph([expression])
