"""First-order 3D acoustic wave operator on a tiny tensor-product DG mesh."""

from __future__ import annotations

import numpy as np

from app.dgfem.operators import apply_inverse_mass, face_lift, weak_divergence, weak_gradient


def wave_rhs(
    state: dict[str, np.ndarray],
    mesh: dict[str, np.ndarray],
    speed: float = 1.0,
    optimized: bool = False,
) -> dict[str, np.ndarray]:
    """Periodic central-flux educational RHS, not the paper's complete workload."""
    pressure = state["pressure"]
    velocity = state["velocity"]
    gradient = weak_gradient(pressure, mesh)
    divergence = weak_divergence(velocity, mesh)
    pressure_jump = np.zeros((*pressure.shape, 2))
    velocity_jump = np.zeros((*velocity.shape, 2))
    # Two traces per element along each structured axis, periodic central flux.
    for axis in range(3):
        left = np.roll(pressure, 1, axis=axis + 1)
        right = np.roll(pressure, -1, axis=axis + 1)
        traces = np.stack((left, right), axis=-1)
        pressure_jump += 0.5 * (traces - pressure[..., None])
        for component in range(3):
            left_v = np.roll(velocity[component], 1, axis=axis + 1)
            right_v = np.roll(velocity[component], -1, axis=axis + 1)
            velocity_jump[component] += 0.5 * (np.stack((left_v, right_v), axis=-1) - velocity[component][..., None])
    lifted_pressure = face_lift(pressure_jump, mesh)
    lifted_velocity = face_lift(velocity_jump, mesh)
    return {
        "pressure": apply_inverse_mass(-speed * divergence + 0.5 * lifted_pressure, mesh),
        "velocity": apply_inverse_mass(-speed * gradient + 0.5 * lifted_velocity, mesh),
    }


def wave_materialization_report() -> dict:
    return {
        "term_rewriting": ["DistAdd", "DistScale", "PropEinsumIdx", "FuseFM", "FuseGrad", "FuseDiv"],
        "materialization": "One contraction per materialized volume/gradient/face expression.",
        "indirection_fusion": "Periodic neighbor and local-node maps composed before trace evaluation.",
        "batched_einsum": "Three spatial gradient components share one loop nest and reference matrix.",
    }
