"""Small array-expression IR for DG-FEM transformations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Expr:
    kind: str
    inputs: tuple["Expr", ...] = ()
    value: Any = None
    subscripts: str | None = None
    name: str = ""
    materialized: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


def placeholder(name: str) -> Expr:
    return Expr("input", name=name)


def gather(value: Expr, indices: Any) -> Expr:
    return Expr("gather", (value,), value=indices)


def einsum(subscripts: str, *inputs: Expr, name: str = "") -> Expr:
    return Expr("einsum", inputs, subscripts=subscripts, name=name)


def elementwise(operation: str, *inputs: Expr) -> Expr:
    return Expr("elementwise", inputs, value=operation)


def evaluate(expr: Expr, values: dict[str, np.ndarray]) -> np.ndarray:
    if expr.kind == "input":
        return values[expr.name]
    args = [evaluate(value, values) for value in expr.inputs]
    if expr.kind == "einsum":
        return np.einsum(expr.subscripts, *args)
    if expr.kind == "gather":
        return args[0][expr.value]
    if expr.kind == "elementwise":
        if expr.value == "add":
            return args[0] + args[1]
        if expr.value == "subtract":
            return args[0] - args[1]
        if expr.value == "multiply":
            return args[0] * args[1]
        if expr.value == "scale":
            return args[0] * expr.metadata["scalar"]
        if expr.value == "where":
            return np.where(args[0], args[1], args[2])
    if expr.kind == "literal":
        return np.asarray(expr.value)
    raise ValueError(f"Unsupported expression kind: {expr.kind}.")


def count_reachable_einsums(expr: Expr, visited: set[int] | None = None) -> int:
    visited = visited or set()
    if id(expr) in visited:
        return 0
    visited.add(id(expr))
    return int(expr.kind == "einsum") + sum(count_reachable_einsums(value, visited) for value in expr.inputs)


def materialization_policy(expr: Expr) -> dict[str, Any]:
    """Safe deterministic baseline: every einsum/output is materialized.

    This implements the paper's single-einsum constraint without Z3. It is not
    claimed to be the minimum-buffer SMT solution.
    """
    decisions: dict[int, bool] = {}
    violations = []

    def visit(node: Expr, output: bool = False) -> None:
        if id(node) in decisions:
            return
        decisions[id(node)] = node.kind == "einsum" or output
        for child in node.inputs:
            visit(child)
        if decisions[id(node)] and node.kind != "einsum":
            if count_reachable_einsums(node) > 1:
                violations.append(node.name or node.kind)

    visit(expr, True)
    return {
        "algorithm": "deterministic_safe_baseline",
        "materialized_nodes": sum(decisions.values()),
        "single_einsum_per_materialized_node": not violations,
        "violations": violations,
        "note": "Not the paper's Z3-minimal materialization solution; unmaterialized operations may be recomputed.",
    }


def fuse_indirection(expr: Expr) -> tuple[Expr, int]:
    """Compose same-axis integer-array gathers; never cross materialization."""
    if expr.kind == "gather" and expr.inputs[0].kind == "gather" and not expr.inputs[0].materialized:
        inner, outer = expr.inputs[0], expr
        return Expr("gather", (inner.inputs[0],), value=inner.value[outer.value]), 1
    fused_inputs = []
    count = 0
    for child in expr.inputs:
        fused, changes = fuse_indirection(child)
        fused_inputs.append(fused)
        count += changes
    return Expr(expr.kind, tuple(fused_inputs), expr.value, expr.subscripts, expr.name,
                expr.materialized, dict(expr.metadata)), count
