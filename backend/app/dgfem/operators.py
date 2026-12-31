"""Small, explicit reference-element and structured DG mesh operations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Operators:
    degree: int
    inverse_mass: np.ndarray
    derivative: np.ndarray
    face_mass: np.ndarray


def operators(degree: int) -> Operators:
    if degree not in {1, 2, 3, 4}:
        raise ValueError("Only polynomial degrees 1 through 4 are supported.")
    nodes = degree + 1
    points = np.linspace(-1, 1, nodes)
    vandermonde = np.vander(points, nodes, increasing=True)
    weights = np.polynomial.legendre.leggauss(nodes)[1] * 2 / nodes
    mass = vandermonde @ np.diag(weights) @ vandermonde.T + np.eye(nodes) * 1e-8
    derivative = np.array([[_lagrange_derivative(points, column, point) for column in range(nodes)] for point in points])
    face_mass = np.zeros((nodes, 2, nodes))
    face_mass[0, 0, 0] = face_mass[-1, 1, -1] = 1.0
    return Operators(degree, np.linalg.inv(mass), derivative, face_mass)


def structured_mesh(degree: int, elements: int = 2) -> dict[str, np.ndarray]:
    ops = operators(degree)
    return {
        "inverse_mass": ops.inverse_mass,
        "derivative": ops.derivative,
        "face_mass": ops.face_mass,
        "metric": np.broadcast_to(np.eye(3)[None, :, :], (elements, 3, 3)).copy(),
        "inverse_jacobian": np.ones(elements),
        "surface_jacobian": np.ones((2, elements)),
        "elements": np.asarray(elements),
        "nodes_per_element": np.asarray((degree + 1) ** 3),
    }


def weak_gradient(field: np.ndarray, mesh: dict[str, np.ndarray]) -> np.ndarray:
    """Direct reference gradient, shape (3, elements, i, j, k)."""
    derivative = mesh["derivative"]
    result = np.zeros((3, *field.shape))
    for element in range(field.shape[0]):
        for axis in range(3):
            result[axis, element] = _apply_axis_matrix(field[element], derivative, axis)
    return result


def _apply_axis_matrix(field: np.ndarray, matrix: np.ndarray, axis: int) -> np.ndarray:
    moved = np.moveaxis(field, axis, -1)
    return np.moveaxis(moved @ matrix.T, -1, axis)


def weak_divergence(vector: np.ndarray, mesh: dict[str, np.ndarray]) -> np.ndarray:
    return sum(weak_gradient(vector[axis], mesh)[axis] for axis in range(3))


def apply_inverse_mass(value: np.ndarray, mesh: dict[str, np.ndarray]) -> np.ndarray:
    result = value
    inverse = mesh["inverse_mass"]
    if result.ndim == 5:
        return np.stack([apply_inverse_mass(component, mesh) for component in result])
    nodes = result.shape[-1]
    full_inverse = np.kron(np.kron(inverse, inverse), inverse)
    return (result.reshape((-1, nodes**3)) @ full_inverse.T).reshape(result.shape) * mesh["inverse_jacobian"][:, None, None, None]


def face_lift(jumps: np.ndarray, mesh: dict[str, np.ndarray]) -> np.ndarray:
    """Apply two endpoint traces per axis using an explicit boundary lift."""
    lifted = np.zeros_like(jumps[..., 0])
    for axis in range(3):
        for boundary, trace_index in ((0, 0), (-1, 1)):
            index = [slice(None)] * jumps.ndim
            index[axis + 1] = boundary
            lifted[tuple(index[:-1])] += jumps[tuple(index[:-1])][..., trace_index]
    return lifted * mesh["surface_jacobian"].mean() * 0.5


def fused_full_gradient(pressure: np.ndarray, mesh: dict[str, np.ndarray]) -> np.ndarray:
    """Apply the three mass-fused tensor-product gradient matrices."""
    inverse = mesh["inverse_mass"]
    fused = inverse @ mesh["derivative"]
    nodes = pressure.shape[-1]
    matrices = [
        np.kron(fused, np.kron(inverse, inverse)),
        np.kron(inverse, np.kron(fused, inverse)),
        np.kron(inverse, np.kron(inverse, fused)),
    ]
    flattened = pressure.reshape((-1, nodes**3))
    return np.stack([(flattened @ matrix.T).reshape(pressure.shape) for matrix in matrices])


def fused_inverse_mass_operators(mesh: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    inverse = mesh["inverse_mass"]
    return {
        "fused_gradient": np.einsum("ik,rkj->rij", inverse, np.broadcast_to(mesh["derivative"][None, :, :], (3, *mesh["derivative"].shape))),
        "fused_face_mass": np.einsum("ik,ifj->ifj", inverse, mesh["face_mass"]),
        "jacobian": mesh["inverse_jacobian"][:, None, None] * mesh["surface_jacobian"][:, :, None],
        "rewrites": ["DistAdd", "DistScale", "PropEinsumIdx", "FuseFM", "FuseGrad", "FuseDiv"],
    }


def _lagrange_derivative(points: np.ndarray, index: int, point: float) -> float:
    total = 0.0
    for j in range(len(points)):
        if j == index:
            continue
        product = 1.0 / (points[index] - points[j])
        for k in range(len(points)):
            if k in {index, j}:
                continue
            product *= (point - points[k]) / (points[index] - points[k])
        total += product
    return total
