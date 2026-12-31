"""Restricted expression parser for computational graph operations."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any

Shape = tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ParsedOperation:
    name: str
    operation: str
    inputs: tuple[str, ...]
    parameters: dict[str, Any]


class ExpressionError(ValueError):
    """Raised when an expression is outside the supported grammar."""


OPERATION_ALIASES = {
    "matmul": "matmul",
    "matrix_multiply": "matmul",
    "add": "add",
    "vector_add": "add",
    "multiply": "multiply",
    "elementwise_multiply": "multiply",
    "relu": "relu",
    "reduce_sum": "reduce_sum",
    "sum": "reduce_sum",
    "reduce_mean": "reduce_mean",
    "mean": "reduce_mean",
    "einsum": "einsum",
}
_PARAMETER_NAMES = {"axis", "axes", "keepdims"}
_ALLOWED_FUNCTIONS = OPERATION_ALIASES.keys()


def parse_expression(expression: str) -> ParsedOperation:
    """Parse ``target = operation(input, ...)`` without executing Python code."""
    try:
        tree = ast.parse(expression.strip(), mode="exec")
    except SyntaxError as error:
        raise ExpressionError("Expression must be valid assignment syntax.") from error

    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assign):
        raise ExpressionError("Use exactly one assignment, for example: c = matmul(a, b).")
    statement = tree.body[0]
    if len(statement.targets) != 1 or not isinstance(statement.targets[0], ast.Name):
        raise ExpressionError("The assignment target must be a single tensor name.")
    if not isinstance(statement.value, ast.Call) or not isinstance(statement.value.func, ast.Name):
        raise ExpressionError("The assigned value must be a supported operation call.")

    operation = OPERATION_ALIASES.get(statement.value.func.id)
    if operation is None:
        raise ExpressionError(f"Unsupported operation: {statement.value.func.id}.")

    inputs: list[str] = []
    parameters: dict[str, Any] = {}
    arguments = statement.value.args
    if operation == "einsum":
        if not arguments or not isinstance(arguments[0], ast.Constant) or not isinstance(arguments[0].value, str):
            raise ExpressionError("einsum requires a string subscript as its first argument.")
        parameters["subscripts"] = arguments[0].value
        arguments = arguments[1:]

    for argument in arguments:
        if not isinstance(argument, ast.Name):
            raise ExpressionError("Operation inputs must be tensor names.")
        inputs.append(argument.id)

    for keyword in statement.value.keywords:
        if keyword.arg is None or keyword.arg not in _PARAMETER_NAMES:
            raise ExpressionError("Only axis, axes and keepdims keyword parameters are supported.")
        if operation not in {"reduce_sum", "reduce_mean"}:
            raise ExpressionError("Only reductions accept keyword parameters.")
        parameters[keyword.arg] = _parse_parameter(keyword.value)

    expected_inputs = 1 if operation in {"relu", "reduce_sum", "reduce_mean"} else 2
    if operation == "einsum":
        if not inputs:
            raise ExpressionError("einsum requires at least one input tensor.")
    elif len(inputs) != expected_inputs:
        raise ExpressionError(f"{operation} requires {expected_inputs} input tensor(s).")

    if "axis" in parameters and "axes" in parameters:
        raise ExpressionError("Use either axis or axes, not both.")
    if "axes" in parameters:
        parameters["axis"] = parameters.pop("axes")
    parameters.setdefault("keepdims", False) if operation in {"reduce_sum", "reduce_mean"} else None

    return ParsedOperation(
        name=statement.targets[0].id,
        operation=operation,
        inputs=tuple(inputs),
        parameters=parameters,
    )


def _parse_parameter(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant) and isinstance(node.value, (bool, int, str)):
        return node.value
    if isinstance(node, (ast.Tuple, ast.List)):
        return tuple(_parse_parameter(item) for item in node.elts)
    raise ExpressionError("Parameters must be integer, boolean, string, or tuple literals.")
