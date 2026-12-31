"""Deterministic DG-FEM transformation/configuration baseline and measurements."""

from __future__ import annotations

import statistics
import time
from typing import Any

import numpy as np

from app.dgfem.operators import fused_inverse_mass_operators
from app.dgfem.wave import wave_rhs

CONFIG_DATABASE = {
    "tensor_gradient_1d:cpu": {"tile_size": 8, "loop_order": "element,i,j,k", "field_batching": True},
    "tensor_gradient_1d:cuda": {"tile_size": 16, "loop_order": "k,j,i,element", "field_batching": True},
    "face_lift_1d:cpu": {"tile_size": 4, "loop_order": "element,face,node", "field_batching": True},
}


def configuration_for(signature: str, target: str = "cpu") -> dict[str, Any]:
    return CONFIG_DATABASE.get(f"{signature}:{target}", {
        "tile_size": 4, "loop_order": "element,i,j,k", "field_batching": False,
        "source": "deterministic_fallback",
    })


def paper_pipeline_report(degree: int) -> dict[str, Any]:
    if degree not in {1, 2, 3, 4}:
        raise ValueError("Polynomial degree must be between 1 and 4.")
    return {
        "degree": degree,
        "term_rewriting": {
            "implemented": ["DistAdd", "DistScale", "PropEinsumIdx", "FuseFM", "FuseGrad", "FuseDiv"],
            "scope": "Recognized structured tensor-product inverse-mass chains; no equality saturation.",
        },
        "materialization": {
            "policy": "safe_single_einsum_baseline",
            "z3_minimization": False,
            "constraint": "At most one contraction per materialized expression.",
        },
        "indirection_fusion": "Same-axis integer-array gather composition without crossing materialization boundaries.",
        "batched_einsum_fusion": "Three gradient components and shared tensor-product coefficients in one loop plan.",
        "configuration": configuration_for("tensor_gradient_1d"),
        "execution": "NumPy CPU; no generated GPU mega-kernel or Feinsum integration.",
    }


def benchmark_paper_baseline(degree: int, repetitions: int = 3) -> dict[str, Any]:
    if not 1 <= repetitions <= 10:
        raise ValueError("repetitions must be between 1 and 10.")
    from app.dgfem.operators import structured_mesh
    mesh = structured_mesh(degree)
    rng = np.random.default_rng(42)
    shape = (2, degree + 1, degree + 1, degree + 1)
    state = {"pressure": rng.standard_normal(shape), "velocity": rng.standard_normal((3, *shape))}
    fused = fused_inverse_mass_operators(mesh)
    samples = []
    for _ in range(repetitions):
        started = time.perf_counter()
        result = wave_rhs(state, mesh, optimized=True)
        samples.append(time.perf_counter() - started)
    reference = wave_rhs(state, mesh, optimized=False)
    for name in result:
        np.testing.assert_allclose(result[name], reference[name], rtol=1e-10, atol=1e-10)
    return {
        "degree": degree, "configuration": paper_pipeline_report(degree)["configuration"],
        "samples_seconds": samples, "median_seconds": statistics.median(samples),
        "numerically_validated": True, "fused_operator_count": len(fused),
        "scope": "Small educational NumPy CPU wave RHS; not paper GPU workload or generated mega-kernel timing.",
    }
