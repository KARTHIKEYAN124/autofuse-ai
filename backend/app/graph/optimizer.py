"""Dependency-preserving DAG optimization and small NumPy execution comparisons."""

from __future__ import annotations

import copy
import statistics
import time
from collections.abc import Callable, Iterable
from typing import Any

import networkx as nx
import numpy as np

from app.graph.engine import ComputationalGraph, GraphValidationError

ELEMENTWISE = {"add", "multiply", "relu"}
COMMUTATIVE = {"add", "multiply"}
LEAVES = {"input", "constant"}
FUSED = "fused_elementwise"


def optimize_graph(
    graph: ComputationalGraph, outputs: Iterable[str] | None = None
) -> tuple[ComputationalGraph, dict[str, Any]]:
    """Optimize a copy of ``graph`` while preserving every requested output."""
    graph.validate()
    _validate_supported_operations(graph)
    requested = set(outputs if outputs is not None else _default_outputs(graph))
    if not requested:
        raise GraphValidationError("The graph requires at least one computed output.")
    missing = requested - set(graph.graph)
    if missing:
        raise GraphValidationError(f"Unknown output tensor(s): {', '.join(sorted(missing))}.")

    original = _clone(graph)
    optimized = _clone(graph)
    original.graph.graph["outputs"] = sorted(requested)
    optimized.graph.graph["outputs"] = sorted(requested)
    report: dict[str, Any] = {
        "constant_folded": 0,
        "dead_nodes_eliminated": 0,
        "common_subexpressions_eliminated": 0,
        "fused_elementwise_nodes": 0,
        "outputs": sorted(requested),
        "rules": [
            "constant_folding",
            "dead_code_elimination",
            "common_subexpression_elimination",
            "compatible_elementwise_fusion",
            "intermediate_buffer_reduction",
            "memory_reuse",
        ],
    }

    _fold_constants(optimized, report)
    _eliminate_dead_code(optimized, requested, report)
    _eliminate_common_subexpressions(optimized, requested, report)
    _fuse_elementwise(optimized, requested, report)
    _eliminate_dead_code(optimized, requested, report)

    optimized.validate()
    _validate_optimized_dependencies(original, optimized, requested)
    baseline_plan = plan_memory(original, requested)
    optimized_plan = plan_memory(optimized, requested)
    return optimized, {
        **report,
        "buffer_reuse_assignments": optimized_plan["reused_buffers"],
        "original_memory_plan": baseline_plan,
        "optimized_memory_plan": optimized_plan,
        "node_reduction": len(original.graph) - len(optimized.graph),
        "operation_reduction": _operation_count(original) - _operation_count(optimized),
        "intermediate_buffer_bytes_saved": (
            baseline_plan["unfused_intermediate_bytes"]
            - optimized_plan["unfused_intermediate_bytes"]
        ),
        "reused_buffer_bytes_saved": (
            baseline_plan["allocated_buffer_bytes"] - optimized_plan["allocated_buffer_bytes"]
        ),
    }


def execute_graph(graph: ComputationalGraph, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Execute a supported graph on NumPy arrays and return all tensor values."""
    graph.validate()
    results = dict(values)
    for name in graph.topological_order():
        node = graph.graph.nodes[name]
        operation = node["operation"]
        if operation in LEAVES:
            if operation == "constant":
                results[name] = node["value"].copy()
            continue
        if operation == FUSED:
            parameters = node["parameters"]
            arguments = [results[input_name] for input_name in parameters["inputs"]]
            results[name] = _execute_fused(parameters, arguments)
            continue
        arguments = [results[input_name] for input_name in _argument_names(graph, name)]
        results[name] = _OPERATIONS[operation](*arguments, **node["parameters"])
    return results


def compare_execution(
    original: ComputationalGraph,
    optimized: ComputationalGraph,
    outputs: list[str],
    repetitions: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Check NumPy numerical equality and time both graph executions."""
    if not 1 <= repetitions <= 10:
        raise ValueError("repetitions must be between 1 and 10.")
    _validate_supported_operations(original)
    _validate_supported_operations(optimized)
    values = _input_values(original, seed)
    baseline = execute_graph(original, values)
    optimized_values = execute_graph(optimized, values)
    for output in outputs:
        np.testing.assert_allclose(
            baseline[output], optimized_values[output], rtol=1e-12, atol=1e-12
        )

    baseline_samples = _timing_samples(lambda: execute_graph(original, values), repetitions)
    optimized_samples = _timing_samples(lambda: execute_graph(optimized, values), repetitions)
    baseline_median = statistics.median(baseline_samples)
    optimized_median = statistics.median(optimized_samples)
    return {
        "numerically_validated": True,
        "validation": "np.testing.assert_allclose(rtol=1e-12, atol=1e-12)",
        "repetitions": repetitions,
        "seed": seed,
        "unoptimized": {
            "samples_seconds": baseline_samples,
            "median_seconds": baseline_median,
        },
        "optimized": {"samples_seconds": optimized_samples, "median_seconds": optimized_median},
        "speedup": baseline_median / optimized_median if optimized_median else float("inf"),
        "timing_scope": "NumPy graph execution only; excludes input generation and correctness validation.",
    }


def plan_memory(graph: ComputationalGraph, outputs: Iterable[str] | None = None) -> dict[str, Any]:
    """Estimate linear-scan buffer reuse from tensor lifetimes and dtype sizes."""
    requested = set(outputs if outputs is not None else _default_outputs(graph))
    order = graph.topological_order()
    last_use = {name: index for index, name in enumerate(order)}
    for index, name in enumerate(order):
        for dependency in graph.graph.predecessors(name):
            last_use[dependency] = max(last_use[dependency], index)

    available: dict[tuple[tuple[int, ...], str], list[tuple[int, str]]] = {}
    allocations: list[dict[str, Any]] = []
    for index, name in enumerate(order):
        data = graph.graph.nodes[name]
        if data["operation"] in LEAVES:
            continue
        key = (tuple(data["shape"]), data["dtype"])
        slots = available.setdefault(key, [])
        reusable = [
            slot for slot in slots if slot[0] < index and slot[1] not in requested
        ]
        if reusable:
            slot = min(reusable)
            slots.remove(slot)
            reuse = slot[1]
        else:
            reuse = None
        allocations.append({"tensor": name, "reuses": reuse, "bytes": data["output_bytes"]})
        if name not in requested:
            slots.append((last_use[name], name))

    unfused = sum(
        data["output_bytes"]
        for name, data in graph.graph.nodes(data=True)
        if data["operation"] not in LEAVES and name not in requested
    )
    return {
        "allocated_buffer_bytes": sum(
            item["bytes"] for item in allocations if item["reuses"] is None
        ),
        "unfused_intermediate_bytes": unfused,
        "reused_buffers": sum(item["reuses"] is not None for item in allocations),
        "allocations": allocations,
        "note": "Storage estimates from dtype sizes; not measured peak process memory.",
    }


def _fold_constants(graph: ComputationalGraph, report: dict[str, Any]) -> None:
    for name in list(graph.topological_order()):
        data = graph.graph.nodes[name]
        operation = data["operation"]
        if operation in LEAVES or operation not in _OPERATIONS:
            continue
        dependencies = _argument_names(graph, name)
        if not all(graph.graph.nodes[item]["operation"] == "constant" for item in dependencies):
            continue
        value = _OPERATIONS[operation](
            *[graph.graph.nodes[item]["value"] for item in dependencies],
            **data["parameters"],
        )
        data.update(
            operation="constant",
            original_operation=operation,
            value=np.asarray(value),
            parameters={},
            flops=0,
            input_bytes=0,
        )
        data.pop("execution_inputs", None)
        graph.graph.remove_edges_from(list(graph.graph.in_edges(name)))
        report["constant_folded"] += 1


def _eliminate_dead_code(
    graph: ComputationalGraph, outputs: set[str], report: dict[str, Any]
) -> None:
    required = set(outputs)
    for output in outputs:
        required.update(nx.ancestors(graph.graph, output))
    removable = set(graph.graph) - required
    report["dead_nodes_eliminated"] += sum(
        graph.graph.nodes[name]["operation"] not in LEAVES
        or "original_operation" in graph.graph.nodes[name]
        for name in removable
    )
    graph.graph.remove_nodes_from(removable)


def _eliminate_common_subexpressions(
    graph: ComputationalGraph, outputs: set[str], report: dict[str, Any]
) -> None:
    while pair := _find_cse_pair(graph, outputs):
        duplicate, canonical = pair
        for successor in list(graph.graph.successors(duplicate)):
            successor_data = graph.graph.nodes[successor]
            if successor_data["operation"] == FUSED:
                _replace_fused_name(successor_data["parameters"], duplicate, canonical)
            else:
                arguments = _argument_names(graph, successor)
                successor_data["execution_inputs"] = [
                    canonical if item == duplicate else item for item in arguments
                ]
            graph.graph.add_edge(canonical, successor)
        graph.graph.remove_edges_from(list(graph.graph.in_edges(duplicate)))
        graph.graph.remove_node(duplicate)
        report["common_subexpressions_eliminated"] += 1


def _find_cse_pair(
    graph: ComputationalGraph, outputs: set[str]
) -> tuple[str, str] | None:
    signatures: dict[str, tuple[Any, ...]] = {}
    groups: dict[tuple[Any, ...], list[str]] = {}
    for name in graph.topological_order():
        data = graph.graph.nodes[name]
        operation = data["operation"]
        if operation in LEAVES or operation == FUSED:
            signatures[name] = (name,)
            continue
        dependencies = tuple(
            signatures[item] for item in _argument_names(graph, name)
        )
        if operation in COMMUTATIVE:
            dependencies = tuple(sorted(dependencies, key=repr))
        signature = (operation, dependencies, _freeze(data["parameters"]))
        signatures[name] = signature
        groups.setdefault(signature, []).append(name)

    for names in groups.values():
        if len(names) < 2:
            continue
        canonical = next((name for name in names if name in outputs), names[0])
        duplicate = next(
            (name for name in names if name != canonical and name not in outputs), None
        )
        if duplicate is not None:
            return duplicate, canonical
    return None


def _fuse_elementwise(
    graph: ComputationalGraph, outputs: set[str], report: dict[str, Any]
) -> None:
    for terminal in reversed(list(graph.topological_order())):
        while terminal in graph.graph and _fuse_one_predecessor(graph, terminal, outputs):
            report["fused_elementwise_nodes"] += 1


def _fuse_one_predecessor(
    graph: ComputationalGraph, terminal: str, outputs: set[str]
) -> bool:
    terminal_data = graph.graph.nodes[terminal]
    if terminal_data["operation"] not in ELEMENTWISE | {FUSED}:
        return False
    terminal_arguments = _argument_names(graph, terminal)
    if terminal_data["operation"] == "relu" and len(terminal_arguments) != 1:
        return False
    if terminal_data["operation"] in {"add", "multiply"} and len(terminal_arguments) != 2:
        return False

    predecessor = next(
        (
            name
            for name in graph.graph.predecessors(terminal)
            if name not in outputs
            and graph.graph.out_degree(name) == 1
            and graph.graph.nodes[name]["operation"] in ELEMENTWISE | {FUSED}
        ),
        None,
    )
    if predecessor is None:
        return False

    predecessor_data = graph.graph.nodes[predecessor]
    producer = _as_fused_program(graph, predecessor)
    consumer = _as_fused_program(graph, terminal)
    producer_output = producer["output"]
    for step in consumer["steps"]:
        step["inputs"] = [
            producer_output if item == predecessor else item for item in step["inputs"]
        ]

    inputs = _unique(
        producer["inputs"]
        + [name for name in consumer["inputs"] if name != predecessor]
    )
    terminal_data["operation"] = FUSED
    terminal_data["parameters"] = {
        "output": terminal,
        "inputs": inputs,
        "steps": producer["steps"] + consumer["steps"],
    }
    terminal_data["flops"] += predecessor_data["flops"]
    terminal_data.pop("execution_inputs", None)
    graph.graph.remove_node(predecessor)
    graph.graph.add_edges_from((input_name, terminal) for input_name in inputs)
    terminal_data["input_bytes"] = sum(
        graph.graph.nodes[input_name]["output_bytes"] for input_name in inputs
    )
    return True


def _as_fused_program(graph: ComputationalGraph, name: str) -> dict[str, Any]:
    data = graph.graph.nodes[name]
    if data["operation"] == FUSED:
        return copy.deepcopy(data["parameters"])
    arguments = _argument_names(graph, name)
    return {
        "output": name,
        "inputs": _unique(arguments),
        "steps": [{"output": name, "operation": data["operation"], "inputs": arguments}],
    }


def _replace_fused_name(parameters: dict[str, Any], old: str, new: str) -> None:
    parameters["inputs"] = _unique(new if item == old else item for item in parameters["inputs"])
    for step in parameters["steps"]:
        step["inputs"] = [new if item == old else item for item in step["inputs"]]


def _execute_fused(parameters: dict[str, Any], arguments: list[np.ndarray]) -> np.ndarray:
    values = dict(zip(parameters["inputs"], arguments, strict=True))
    for step in parameters["steps"]:
        values[step["output"]] = _OPERATIONS[step["operation"]](
            *[values[input_name] for input_name in step["inputs"]]
        )
    return values[parameters["output"]]


def _validate_optimized_dependencies(
    original: ComputationalGraph, optimized: ComputationalGraph, outputs: set[str]
) -> None:
    if not nx.is_directed_acyclic_graph(optimized.graph):
        raise GraphValidationError("Optimization produced a cyclic graph.")
    for output in outputs:
        if output not in optimized.graph:
            raise GraphValidationError(f"Optimization removed required output '{output}'.")
        original_data = original.graph.nodes[output]
        optimized_data = optimized.graph.nodes[output]
        if original_data["shape"] != optimized_data["shape"]:
            raise GraphValidationError(f"Optimization changed shape of '{output}'.")
        if original_data["dtype"] != optimized_data["dtype"]:
            raise GraphValidationError(f"Optimization changed dtype of '{output}'.")

    optimized.validate()
    for name, data in optimized.graph.nodes(data=True):
        if data["operation"] in LEAVES:
            continue
        arguments = _argument_names(optimized, name)
        if set(arguments) != set(optimized.graph.predecessors(name)):
            raise GraphValidationError(f"Optimization invalidated dependencies of '{name}'.")
        if data["operation"] == FUSED:
            _validate_fused_dependencies(name, data["parameters"])


def _validate_fused_dependencies(name: str, parameters: dict[str, Any]) -> None:
    inputs = parameters["inputs"]
    if len(inputs) != len(set(inputs)):
        raise GraphValidationError(f"Fused output '{name}' has duplicate external inputs.")
    available = set(inputs)
    for step in parameters["steps"]:
        if any(input_name not in available for input_name in step["inputs"]):
            raise GraphValidationError(f"Fused output '{name}' has an invalid step dependency.")
        available.add(step["output"])
    if parameters["output"] != name or name not in available:
        raise GraphValidationError(f"Fused output '{name}' has an invalid result step.")


def _argument_names(graph: ComputationalGraph, name: str) -> list[str]:
    data = graph.graph.nodes[name]
    if data["operation"] == FUSED:
        return list(data["parameters"]["inputs"])
    if "execution_inputs" in data:
        return list(data["execution_inputs"])
    return list(graph.graph.predecessors(name))


def _validate_supported_operations(graph: ComputationalGraph) -> None:
    supported = set(_OPERATIONS) | LEAVES | {FUSED}
    unsupported = {
        data["operation"]
        for _, data in graph.graph.nodes(data=True)
        if data["operation"] not in supported
    }
    if unsupported:
        raise GraphValidationError(
            f"Unsupported operation(s): {', '.join(sorted(unsupported))}."
        )


def _input_values(graph: ComputationalGraph, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        name: rng.standard_normal(data["shape"]).astype(data["dtype"])
        for name, data in graph.graph.nodes(data=True)
        if data["operation"] == "input"
    }


def _timing_samples(call: Callable[[], Any], repetitions: int) -> list[float]:
    samples = []
    for _ in range(repetitions):
        started = time.perf_counter()
        call()
        samples.append(time.perf_counter() - started)
    return samples


def _clone(graph: ComputationalGraph) -> ComputationalGraph:
    cloned = ComputationalGraph()
    cloned.graph = copy.deepcopy(graph.graph)
    return cloned


def _default_outputs(graph: ComputationalGraph) -> list[str]:
    return [
        name
        for name, data in graph.graph.nodes(data=True)
        if graph.graph.out_degree(name) == 0 and data["operation"] not in LEAVES
    ]


def _operation_count(graph: ComputationalGraph) -> int:
    return sum(
        data["operation"] not in LEAVES for _, data in graph.graph.nodes(data=True)
    )


def _unique(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple(sorted((key, _freeze(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


_OPERATIONS = {
    "matmul": np.matmul,
    "add": np.add,
    "multiply": np.multiply,
    "relu": lambda value: np.maximum(value, 0),
    "reduce_sum": np.sum,
    "reduce_mean": np.mean,
    "einsum": np.einsum,
}
