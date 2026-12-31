import numpy as np
import pytest

from app.dgfem.operators import structured_mesh, weak_gradient
from app.dgfem.systems import curl, euler_rhs, jacobian, maxwell_rhs


def state(degree: int, components: int) -> np.ndarray:
    rng = np.random.default_rng(42)
    shape = (components, 2, degree + 1, degree + 1, degree + 1)
    result = rng.standard_normal(shape)
    if components == 5:
        result[0] = np.abs(result[0]) + 1
        result[4] += 3
    return result


@pytest.mark.parametrize("degree", [1, 2, 3, 4])
def test_euler_test_operator_shapes_and_finite_values(degree: int) -> None:
    values = state(degree, 5)
    result = euler_rhs(values, structured_mesh(degree))

    assert result.shape == values.shape
    assert np.isfinite(result).all()


@pytest.mark.parametrize("degree", [1, 2, 3, 4])
def test_maxwell_test_operator_shapes_and_finite_values(degree: int) -> None:
    electric, magnetic = state(degree, 3), state(degree, 3)
    rhs_e, rhs_h = maxwell_rhs(electric, magnetic, structured_mesh(degree))

    assert rhs_e.shape == electric.shape
    assert rhs_h.shape == magnetic.shape
    assert np.isfinite(rhs_e).all() and np.isfinite(rhs_h).all()


def test_curl_uses_six_off_diagonal_partial_derivatives() -> None:
    mesh = structured_mesh(1)
    field = state(1, 3)
    gradient = jacobian(field, mesh)
    result = curl(field, mesh)

    np.testing.assert_allclose(result[0], gradient[2, 1] - gradient[1, 2])
    np.testing.assert_allclose(result[1], gradient[0, 2] - gradient[2, 0])
    np.testing.assert_allclose(result[2], gradient[1, 0] - gradient[0, 1])
