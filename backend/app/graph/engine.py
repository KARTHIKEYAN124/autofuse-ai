"""NetworkX-backed computational graph with shape and cost inference."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import zip_longest
from typing import Any, Iterable, Mapping

import networkx as nx

import numpy as np

from app.graph.parser import ParsedOperation, Shape, parse_expression


class GraphValidationError(ValueError):
    """Raised when graph dependencies, shapes, or operation parameters are invalid."""


@dataclass(frozen=True, slots=True)
class TensorSpec:
    name: str
    shape: Shape
    dtype: str = "float32"
    values: list[float] | None = None


class ComputationalGraph:
    """A directed acyclic graph of tensor inputs and supported operations.

    Memory values estimate tensor storage, not peak allocator or runtime memory.
    FLOP values are conventional operation-count estimates, not measurements.
    """

    def __init__(self) -> None:
        self.graph = nx.DiGraph()

    @property
    def inputs(self) -> list[str]:
        return [name for name, data in self.graph.nodes(data=True) if data["operation"] in {"input", "constant"}]

    def add_input(
        self,
        name: str,
        shape: Iterable[int],
        dtype: str = "float32",
        values: Iterable[float] | None = None,
    ) -> None:
        self._check_name(name)
        if dtype not in {"float16", "float32", "float64", "int32", "int64"}:
            raise GraphValidationError(f"Unsupported dtype: {dtype}.")
        normalized_shape = tuple(shape)
        if any(isinstance(size, bool) or not isinstance(size, int) or size <= 0 for size in normalized_shape):
            raise GraphValidationError(f"Tensor '{name}' dimensions must be positive integers.")
        constant_value = None
        if values is not None:
            constant_value = np.asarray(list(values), dtype=dtype)
            if constant_value.size != _element_count(normalized_shape):
                raise GraphValidationError(f"Tensor '{name}' values do not match its shape.")
            constant_value = constant_value.reshape(normalized_shape)
        self.graph.add_node(
            name,
            operation="constant" if constant_value is not None else "input",
            value=constant_value,
            shape=normalized_shape,
            dtype=dtype,
            parameters={},
            flops=0,
            input_bytes=0,
            output_bytes=_element_count(normalized_shape) * _dtype_size(dtype),
        )

    def add_operation(
        self,
        name: str,
        operation: str,
        inputs: Iterable[str],
        parameters: Mapping[str, Any] | None = None,
    ) -> None:
        self._check_name(name)
        input_names = tuple(inputs)
        if not input_names:
            raise GraphValidationError(f"Operation '{name}' requires an input.")
        missing = [input_name for input_name in input_names if input_name not in self.graph]
        if missing:
            raise GraphValidationError(f"Unknown input tensor(s): {', '.join(missing)}.")

        params = dict(parameters or {})
        shapes = [self.graph.nodes[input_name]["shape"] for input_name in input_names]
        dtype = self.graph.nodes[input_names[0]]["dtype"]
        shape, flops = _infer_operation(operation, shapes, params)
        self.graph.add_node(
            name,
            operation=operation,
            execution_inputs=list(input_names),
            shape=shape,
            dtype=dtype,
            parameters=params,
            flops=flops,
            input_bytes=sum(self.graph.nodes[input_name]["output_bytes"] for input_name in input_names),
            output_bytes=_element_count(shape) * _dtype_size(dtype),
        )
        self.graph.add_node(name)
        self.graph.add_edges_from((input_name, name) for input_name in input_names)
        if not nx.is_directed_acyclic_graph(self.graph):
            self.graph.remove_node(name)
            raise GraphValidationError("Operation would create a dependency cycle.")

    def add_expression(self, expression: str) -> ParsedOperation:
        parsed = parse_expression(expression)
        self.add_operation(parsed.name, parsed.operation, parsed.inputs, parsed.parameters)
        return parsed

    def validate(self) -> None:
        if not nx.is_directed_acyclic_graph(self.graph):
            raise GraphValidationError("The computational graph must be acyclic.")
        if not self.inputs:
            raise GraphValidationError("The graph requires at least one input tensor.")
        for name in nx.topological_sort(self.graph):
            for dependency in self.graph.predecessors(name):
                if dependency not in self.graph:
                    raise GraphValidationError(f"Missing dependency '{dependency}' for '{name}'.")

    def topological_order(self) -> list[str]:
        self.validate()
        return list(nx.topological_sort(self.graph))

    def summary(self) -> dict[str, int]:
        input_bytes = sum(self.graph.nodes[name]["output_bytes"] for name in self.inputs)
        output_bytes = sum(
            self.graph.nodes[name]["output_bytes"]
            for name, data in self.graph.nodes(data=True)
            if data["operation"] not in {"input", "constant"}
        )
        return {
            "total_flops": sum(self.graph.nodes[name]["flops"] for name in self.graph),
            "input_bytes": input_bytes,
            "intermediate_and_output_bytes": output_bytes,
            "estimated_memory_bytes": input_bytes + output_bytes,
        }

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        nodes = []
        for name in self.topological_order():
            data = self.graph.nodes[name]
            nodes.append({
                "id": name,
                "operation": data["operation"],
                "shape": list(data["shape"]),
                "dtype": data["dtype"],
                "parameters": data["parameters"],
                "flops": data["flops"],
                "input_bytes": data["input_bytes"],
                "output_bytes": data["output_bytes"],
            })
        return {
            "nodes": nodes,
            "edges": [
                {"id": f"{source}->{target}", "source": source, "target": target}
                for source, target in self.graph.edges()
            ],
            "topological_order": self.topological_order(),
            **self.summary(),
        }

    @classmethod
    def from_expressions(
        cls,
        inputs: Iterable[TensorSpec],
        expressions: Iterable[str],
    ) -> "ComputationalGraph":
        graph = cls()
        for tensor in inputs:
            graph.add_input(tensor.name, tensor.shape, tensor.dtype, tensor.values)
        for expression in expressions:
            graph.add_expression(expression)
        graph.validate()
        return graph

    def _check_name(self, name: str) -> None:
        if name in self.graph:
            raise GraphValidationError(f"Tensor '{name}' is already defined; assignments cannot be overwritten.")


def _infer_operation(
    operation: str,
    shapes: list[Shape],
    parameters: dict[str, Any],
) -> tuple[Shape, int]:
    if operation == "matmul":
        return _infer_matmul(shapes)
    if operation in {"add", "multiply"}:
        output_shape = _broadcast_shapes(shapes)
        flops = _element_count(output_shape) * (len(shapes) - 1)
        return output_shape, flops
    if operation == "relu":
        return shapes[0], _element_count(shapes[0])
    if operation in {"reduce_sum", "reduce_mean"}:
        return _infer_reduction(shapes[0], parameters, operation == "reduce_mean")
    if operation == "einsum":
        return _infer_einsum(shapes, parameters)
    raise GraphValidationError(f"Unsupported operation: {operation}.")


def _infer_matmul(shapes: list[Shape]) -> tuple[Shape, int]:
    if len(shapes) != 2 or any(len(shape) not in {1, 2} for shape in shapes):
        raise GraphValidationError("matmul requires two vector or matrix inputs.")
    left, right = shapes
    if left[-1] != (right[0] if len(right) == 1 else right[-2]):
        raise GraphValidationError(f"matmul inner dimensions do not match: {left} and {right}.")
    if len(left) == 1 and len(right) == 1:
        return (), max(2 * left[0] - 1, 0)
    if len(left) == 1:
        return (right[-1],), right[-1] * max(2 * left[0] - 1, 0)
    if len(right) == 1:
        return (left[0],), left[0] * max(2 * left[-1] - 1, 0)
    output = (left[0], right[1])
    return output, 2 * left[0] * left[1] * right[1]


def _broadcast_shapes(shapes: list[Shape]) -> Shape:
    output: list[int] = []
    for dimensions in zip_longest(*(reversed(shape) for shape in shapes), fillvalue=1):
        size = max(dimensions)
        if any(dimension not in {1, size} for dimension in dimensions):
            raise GraphValidationError(f"Input shapes cannot be broadcast together: {shapes}.")
        output.append(size)
    return tuple(reversed(output))


def _infer_reduction(shape: Shape, parameters: dict[str, Any], is_mean: bool) -> tuple[Shape, int]:
    if set(parameters) - {"axis", "keepdims"}:
        raise GraphValidationError("Reductions only accept axis and keepdims.")
    keepdims = parameters.get("keepdims", False)
    if not isinstance(keepdims, bool):
        raise GraphValidationError("keepdims must be a boolean.")
    axis = parameters.get("axis")
    axes = (axis,) if isinstance(axis, int) and not isinstance(axis, bool) else axis
    if axes is None:
        axes = tuple(range(len(shape)))
    if not isinstance(axes, (tuple, list)) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in axes
    ):
        raise GraphValidationError("axis must be an integer or a tuple of integers.")
    normalized_axes = tuple(item + len(shape) if item < 0 else item for item in axes)
    if len(set(normalized_axes)) != len(normalized_axes) or any(
        item < 0 or item >= len(shape) for item in normalized_axes
    ):
        raise GraphValidationError(f"Reduction axis is invalid for shape {shape}.")
    output_shape = tuple(
        1 if keepdims and index in normalized_axes else size
        for index, size in enumerate(shape)
        if keepdims or index not in normalized_axes
    )
    reduced_elements = math.prod(shape[index] for index in normalized_axes)
    flops = max(_element_count(shape) - _element_count(output_shape), 0)
    if is_mean:
        flops += _element_count(output_shape)
    return output_shape, flops


def _infer_einsum(shapes: list[Shape], parameters: dict[str, Any]) -> tuple[Shape, int]:
    subscripts = parameters.get("subscripts")
    if not isinstance(subscripts, str) or set(parameters) != {"subscripts"}:
        raise GraphValidationError("einsum requires a subscript string.")
    compact = subscripts.replace(" ", "")
    if compact.count("->") > 1:
        raise GraphValidationError("Invalid einsum output specification.")
    input_spec, separator, output_spec = compact.partition("->")
    input_labels = input_spec.split(",")
    if len(input_labels) != len(shapes) or any(not labels.isalpha() for labels in input_labels):
        raise GraphValidationError("einsum needs one letter-based subscript per input dimension.")
    if any(len(labels) != len(shape) for labels, shape in zip(input_labels, shapes)):
        raise GraphValidationError("einsum subscript rank does not match its input shape.")
    all_labels = "".join(input_labels)
    label_inputs = {
        label: sum(label in labels for labels in input_labels) for label in set(all_labels)
    }
    if not separator:
        output_spec = "".join(sorted(
            label for label in set(all_labels)
            if all_labels.count(label) == 1 and label_inputs[label] == 1
        ))
    if not output_spec.isalpha() and output_spec:
        raise GraphValidationError("einsum output subscripts must be letters.")
    if len(set(output_spec)) != len(output_spec) or any(
        label not in "".join(input_labels) for label in output_spec
    ):
        raise GraphValidationError("einsum output labels must be unique input labels.")

    dimensions: dict[str, int] = {}
    contracted = set("".join(input_labels)) - set(output_spec)
    for labels, shape in zip(input_labels, shapes):
        for label, size in zip(labels, shape):
            if label in dimensions and dimensions[label] != size:
                raise GraphValidationError(f"einsum dimension mismatch for label '{label}'.")
            dimensions[label] = size
    output_shape = tuple(dimensions[label] for label in output_spec)
    contraction_size = math.prod(dimensions[label] for label in contracted)
    flops = _element_count(output_shape) * max(2 * (len(shapes) - 1) * contraction_size, 0)
    if len(shapes) == 1:
        flops = max(_element_count(shapes[0]) - _element_count(output_shape), 0)
    elif not contracted:
        flops = _element_count(output_shape) * (len(shapes) - 1)
    return output_shape, flops


def _element_count(shape: Shape) -> int:
    return math.prod(shape)


def _dtype_size(dtype: str) -> int:
    return {"float16": 2, "float32": 4, "float64": 8, "int32": 4, "int64": 8}[dtype]
