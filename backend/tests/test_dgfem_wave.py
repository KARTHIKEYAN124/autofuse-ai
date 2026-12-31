import numpy as np
import pytest

from app.dgfem.ir import einsum, evaluate, fuse_indirection, gather, materialization_policy, placeholder
from app.dgfem.operators import apply_inverse_mass, fused_inverse_mass_operators, structured_mesh, weak_gradient
from app.dgfem.wave import wave_rhs


def wave_state(degree: int, seed: int = 42) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    shape = (2, degree + 1, degree + 1, degree + 1)
    return {"pressure": rng.standard_normal(shape), "velocity": rng.standard_normal((3, *shape))}


@pytest.mark.parametrize("degree", [1, 2, 3, 4])
def test_wave_rhs_runs_for_supported_degrees(degree: int) -> None:
    state = wave_state(degree)
    result = wave_rhs(state, structured_mesh(degree))

    assert result["pressure"].shape == state["pressure"].shape
    assert result["velocity"].shape == state["velocity"].shape
    assert all(np.isfinite(value).all() for value in result.values())


@pytest.mark.parametrize("degree", [1, 2, 3, 4])
def test_wave_mass_gradient_fusion_matches_direct_evaluation(degree: int) -> None:
    mesh = structured_mesh(degree)
    state = wave_state(degree)
    direct = apply_inverse_mass(weak_gradient(state["pressure"], mesh), mesh)
    from app.dgfem.operators import fused_full_gradient
    actual = fused_full_gradient(state["pressure"], mesh)

    np.testing.assert_allclose(actual, direct, rtol=1e-10, atol=1e-10)


def test_indirection_fusion_preserves_gather() -> None:
    source = placeholder("source")
    first = np.asarray([0, 2, 1])
    second = np.asarray([2, 0])
    nested = gather(gather(source, first), second)
    fused, count = fuse_indirection(nested)
    values = {"source": np.asarray([10.0, 20.0, 30.0])}

    assert count == 1
    np.testing.assert_array_equal(evaluate(fused, values), evaluate(nested, values))


def test_materialization_safe_baseline_enforces_single_einsum() -> None:
    left, right = placeholder("a"), placeholder("b")
    expression = einsum("e,ij,ej->ei", placeholder("j"), placeholder("d"), einsum("ij,ej->ei", left, right))
    report = materialization_policy(expression)

    assert report["single_einsum_per_materialized_node"] is True
    assert report["materialized_nodes"] == 2
