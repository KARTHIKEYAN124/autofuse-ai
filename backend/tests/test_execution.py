import numpy as np
import pytest

from app.execution import autofuse_cpu
from app.execution.benchmarks import run_benchmark


@pytest.fixture
def matrices() -> tuple[np.ndarray, np.ndarray]:
    left = np.arange(30, dtype=np.float64).reshape(5, 6) / 10 - 1
    right = np.arange(42, dtype=np.float64).reshape(6, 7) / 20
    return left, right


@pytest.mark.parametrize("threads", [1, 2, 4])
def test_matrix_multiplication_matches_numpy(
    matrices: tuple[np.ndarray, np.ndarray], threads: int
) -> None:
    left, right = matrices
    actual = autofuse_cpu.matmul(left, right, threads, threads > 1)

    np.testing.assert_allclose(actual, left @ right)


@pytest.mark.parametrize(
    ("operation", "reference"),
    [
        ("add", np.add),
        ("subtract", np.subtract),
        ("multiply", np.multiply),
        ("relu", lambda value: np.maximum(value, 0)),
        ("absolute", np.absolute),
        ("reduce_sum", np.sum),
    ],
)
@pytest.mark.parametrize("threads", [1, 2])
def test_operations_match_numpy(operation: str, reference, threads: int) -> None:
    values = np.linspace(-20, 30, 10000, dtype=np.float64)
    arguments = (values, values[::-1].copy()) if operation in {"add", "subtract", "multiply"} else (values,)

    actual = getattr(autofuse_cpu, operation)(*arguments, threads, threads > 1)

    np.testing.assert_allclose(actual, reference(*arguments), rtol=1e-12, atol=1e-12)


def test_invalid_shapes_and_thread_counts_are_rejected(
    matrices: tuple[np.ndarray, np.ndarray]
) -> None:
    left, right = matrices
    with pytest.raises(ValueError, match="inner dimensions"):
        autofuse_cpu.matmul(left, left)
    with pytest.raises(ValueError, match="same shape"):
        autofuse_cpu.add(left, right)
    with pytest.raises(ValueError, match="positive"):
        autofuse_cpu.reduce_sum(left, 0, True)
    with pytest.raises(ValueError, match="Sequential"):
        autofuse_cpu.reduce_sum(left, 2, False)


def test_benchmark_reports_real_metrics_and_numpy_validation() -> None:
    result = run_benchmark("matmul", 16, [1, 2], repetitions=2)

    assert result["results"][0]["execution"] == "sequential"
    assert result["results"][0]["speedup"] == 1.0
    assert result["results"][0]["parallel_efficiency"] == 1.0
    assert result["results"][1]["execution"] == "openmp"
    for measurement in result["results"]:
        assert measurement["numpy_validated"]
        assert len(measurement["samples_seconds"]) == 2
        assert measurement["median_seconds"] > 0
        assert measurement["speedup"] > 0
        assert measurement["parallel_efficiency"] > 0
        assert measurement["memory"]["native_output_buffer_bytes"] > 0
