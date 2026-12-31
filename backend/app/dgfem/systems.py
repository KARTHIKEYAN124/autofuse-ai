"""Small educational Euler/Maxwell DG test operators with explicit flux models."""

from __future__ import annotations

import numpy as np

from app.dgfem.operators import apply_inverse_mass, face_lift, weak_divergence, weak_gradient

GAMMA = 1.4


def euler_rhs(state: np.ndarray, mesh: dict[str, np.ndarray], optimized: bool = False) -> np.ndarray:
    """3D compressible Euler volume operator plus periodic Rusanov traces.

    state = (rho, rho*u, rho*v, rho*w, energy), with gamma=1.4. This is an
    educational test workload, not the paper's exact Euler solver.
    """
    if state.shape[0] != 5:
        raise ValueError("Euler state requires five conserved variables.")
    rho = np.maximum(state[0], 1e-8)
    momentum = state[1:4]
    velocity = momentum / rho
    pressure = (GAMMA - 1) * (state[4] - 0.5 * rho * np.sum(velocity**2, axis=0))
    rhs = np.zeros_like(state)
    for axis in range(3):
        flux = np.empty_like(state)
        flux[0] = momentum[axis]
        flux[1:4] = momentum * velocity[axis] + pressure * np.eye(3)[axis][:, None, None, None, None]
        flux[4] = (state[4] + pressure) * velocity[axis]
        divergence = weak_divergence(flux, mesh)
        left = np.roll(flux, 1, axis=axis + 2)
        right = np.roll(flux, -1, axis=axis + 2)
        center = 0.5 * (left + right) - flux
        alpha = np.max(np.abs(velocity[axis]) + np.sqrt(np.maximum(GAMMA * pressure / rho, 0)))
        rusanov = center - 0.5 * alpha * (np.roll(state, 1, axis=axis + 1) - state)
        lifted = face_lift(np.stack((rusanov, rusanov), axis=-1), mesh)
        rhs -= apply_inverse_mass(divergence + lifted, mesh)
    return rhs


def maxwell_rhs(electric: np.ndarray, magnetic: np.ndarray, mesh: dict[str, np.ndarray], optimized: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Normalized 3D Maxwell curl system with a small periodic central trace.

    dE/dt = curl(H), dH/dt = -curl(E), in normalized material units.
    The paper's material coefficients and full flux boundary treatment are not included.
    """
    electric_curl = curl(electric, mesh)
    magnetic_curl = curl(magnetic, mesh)
    trace_e = np.roll(electric, 1, axis=1) - electric
    trace_h = np.roll(magnetic, -1, axis=1) - magnetic
    return (
        apply_inverse_mass(magnetic_curl + 0.5 * face_lift(np.stack((trace_h, trace_h), axis=-1), mesh), mesh),
        apply_inverse_mass(-electric_curl + 0.5 * face_lift(np.stack((trace_e, trace_e), axis=-1), mesh), mesh),
    )


def jacobian(field: np.ndarray, mesh: dict[str, np.ndarray]) -> np.ndarray:
    return np.stack([weak_gradient(component, mesh) for component in field], axis=1)


def curl(field: np.ndarray, mesh: dict[str, np.ndarray]) -> np.ndarray:
    if field.shape[0] != 3:
        raise ValueError("Curl requires three vector components.")
    gradient = jacobian(field, mesh)
    result = np.zeros_like(field)
    # gradient[spatial derivative, field component, ...]
    result[0] = gradient[2, 1] - gradient[1, 2]
    result[1] = gradient[0, 2] - gradient[2, 0]
    result[2] = gradient[1, 0] - gradient[0, 1]
    return result


def euler_reference(state: np.ndarray, mesh: dict[str, np.ndarray]) -> np.ndarray:
    return euler_rhs(state, mesh, optimized=False)


def maxwell_reference(electric: np.ndarray, magnetic: np.ndarray, mesh: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return maxwell_rhs(electric, magnetic, mesh, optimized=False)
