"""Feature extraction for real, measured kernel configuration records."""

from __future__ import annotations

import os
import platform
from typing import Any

import numpy as np

from app.execution.cuda_backend import cuda_status
from app.graph.engine import ComputationalGraph

FEATURE_NAMES = [
    "logical_cpu_count", "cpu_frequency_mhz", "cpu_l3_cache_bytes", "gpu_available",
    "gpu_shared_memory_bytes", "tensor_elements", "tensor_rank", "tensor_largest_dimension",
    "graph_nodes", "graph_edges", "graph_depth", "input_bytes", "intermediate_bytes",
    "estimated_memory_bytes", "total_flops", "arithmetic_intensity", "tile_size",
    "threads", "fusion_enabled", "fused_operations", "operation_matmul",
    "operation_elementwise", "operation_reduction",
]


def hardware_features() -> dict[str, float]:
    cuda = cuda_status()
    device = cuda["devices"][0] if cuda["devices"] else {}
    return {
        "logical_cpu_count": float(os.cpu_count() or 1),
        "cpu_frequency_mhz": _cpu_frequency(),
        "cpu_l3_cache_bytes": _l3_cache_size(),
        "gpu_available": float(cuda["available"]),
        "gpu_shared_memory_bytes": float(device.get("shared_memory_per_block_bytes", 0)),
    }


def extract_features(
    config: dict[str, Any],
    graph: ComputationalGraph | None = None,
) -> dict[str, float]:
    shape = tuple(config.get("shape", (config["size"],)))
    elements = int(np.prod(shape))
    total_flops = int(config.get("flops", elements * (2 if config["operation"] == "matmul" else 1)))
    input_bytes = int(config.get("input_bytes", elements * 8))
    intermediate_bytes = int(config.get("intermediate_bytes", elements * 8))
    features = {
        **hardware_features(),
        "tensor_elements": float(elements),
        "tensor_rank": float(len(shape)),
        "tensor_largest_dimension": float(max(shape, default=0)),
        "graph_nodes": float(config.get("graph_nodes", 1)),
        "graph_edges": float(config.get("graph_edges", 0)),
        "graph_depth": float(config.get("graph_depth", 1)),
        "input_bytes": float(input_bytes),
        "intermediate_bytes": float(intermediate_bytes),
        "estimated_memory_bytes": float(input_bytes + intermediate_bytes),
        "total_flops": float(total_flops),
        "arithmetic_intensity": total_flops / max(input_bytes + intermediate_bytes, 1),
        "tile_size": float(config["tile_size"]),
        "threads": float(config["threads"]),
        "fusion_enabled": float(config.get("fusion_enabled", False)),
        "fused_operations": float(config.get("fused_operations", 0)),
        "operation_matmul": float(config["operation"] == "matmul"),
        "operation_elementwise": float(config["operation"] in {"add", "subtract", "multiply", "relu", "absolute", "fused_add_multiply_relu"}),
        "operation_reduction": float(config["operation"] == "reduce_sum"),
    }
    if graph is not None:
        summary = graph.summary()
        features.update({
            "graph_nodes": float(len(graph.graph)),
            "graph_edges": float(graph.graph.number_of_edges()),
            "graph_depth": float(len(_topological_generations(graph))),
            "input_bytes": float(summary["input_bytes"]),
            "intermediate_bytes": float(summary["intermediate_and_output_bytes"]),
            "estimated_memory_bytes": float(summary["estimated_memory_bytes"]),
            "total_flops": float(summary["total_flops"]),
            "arithmetic_intensity": summary["total_flops"] / max(summary["estimated_memory_bytes"], 1),
        })
    return features


def feature_vector(features: dict[str, float]) -> list[float]:
    return [float(features[name]) for name in FEATURE_NAMES]


def hardware_metadata() -> dict[str, Any]:
    return {"platform": platform.platform(), "processor": platform.processor(), **hardware_features()}


def _topological_generations(graph: ComputationalGraph) -> list[list[str]]:
    import networkx as nx
    return list(nx.topological_generations(graph.graph))


def _cpu_frequency() -> float:
    if platform.system() != "Windows":
        return 0.0
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return float(winreg.QueryValueEx(key, "~MHz")[0])
    except OSError:
        return 0.0


def _l3_cache_size() -> float:
    if platform.system() != "Windows":
        return 0.0
    try:
        import ctypes
        from ctypes import wintypes
        class CacheInfo(ctypes.Structure):
            _fields_ = [("level", wintypes.BYTE), ("associativity", wintypes.BYTE),
                        ("line_size", wintypes.WORD), ("size", wintypes.DWORD), ("type", wintypes.DWORD)]
        class Relationship(ctypes.Structure):
            _fields_ = [("cache", CacheInfo), ("group", wintypes.WORD * 2)]
        class Info(ctypes.Structure):
            _fields_ = [("relationship", wintypes.DWORD), ("size", wintypes.DWORD), ("data", Relationship)]
        size = wintypes.DWORD()
        kernel32 = ctypes.windll.kernel32
        kernel32.GetLogicalProcessorInformationEx(2, None, ctypes.byref(size))
        buffer = (ctypes.c_byte * size.value)()
        if not kernel32.GetLogicalProcessorInformationEx(2, buffer, ctypes.byref(size)):
            return 0.0
        offset = 0
        while offset < size.value:
            relationship = int.from_bytes(buffer[offset:offset + 4], "little")
            length = int.from_bytes(buffer[offset + 4:offset + 8], "little")
            if relationship == 2:
                cache = Info.from_buffer_copy(bytes(buffer[offset:offset + ctypes.sizeof(Info)]))
                if cache.data.cache.level == 3:
                    return float(cache.data.cache.size)
            if not length:
                break
            offset += length
    except (OSError, ValueError, TypeError):
        pass
    return 0.0
