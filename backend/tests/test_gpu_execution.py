from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.execution.cuda_backend import cuda_status, execute_cuda
from app.execution.gpu import gpu_capabilities, run_gpu_benchmark
from app.execution.triton_backend import triton_status
from app.main import app

client = TestClient(app)


def test_hardware_detection_is_cpu_safe() -> None:
    capabilities = gpu_capabilities()

    assert capabilities["cpu_fallback"] is True
    assert capabilities["runtime_verification"] in {"pending", "available"}
    assert isinstance(capabilities["cuda"]["available"], bool)
    assert isinstance(capabilities["triton"]["available"], bool)


@pytest.mark.parametrize(
    ("operation", "size"),
    [("matmul", 16), ("add", 1000), ("subtract", 1000), ("multiply", 1000),
     ("relu", 1000), ("absolute", 1000), ("fused_add_multiply_relu", 1000)],
)
def test_cpu_fallback_validates_all_gpu_operations(operation: str, size: int) -> None:
    with (
        patch("app.execution.gpu.cuda_status", return_value={"available": False}),
        patch("app.execution.gpu.triton_status", return_value={"available": False}),
    ):
        result = run_gpu_benchmark(operation, size, "auto", 32, repetitions=2)

    assert result["backend"] == "cpu"
    assert result["fallback_used"] is True
    assert result["numerically_validated"] is True
    assert result["runtime_verification"] == "cpu_verified"
    assert result["median_seconds"] > 0


def test_explicit_gpu_backend_does_not_silently_fallback() -> None:
    with patch("app.execution.gpu.cuda_status", return_value={"available": False}):
        with pytest.raises(RuntimeError, match="CUDA is unavailable"):
            run_gpu_benchmark("add", 128, "cuda", 256)


def test_gpu_capability_endpoint() -> None:
    response = client.get("/api/v1/execution/gpu/capabilities")

    assert response.status_code == 200
    assert response.json()["cpu_fallback"] is True
    assert "cuda" in response.json()
    assert "triton" in response.json()


def test_gpu_benchmark_endpoint_uses_fallback() -> None:
    response = client.post("/api/v1/execution/gpu/benchmark", json={
        "operation": "fused_add_multiply_relu", "size": 128,
        "backend": "auto", "block_size": 64, "repetitions": 1,
    })

    assert response.status_code == 200
    body = response.json()
    assert body["backend"] == "cpu"
    assert body["numerically_validated"] is True


@pytest.mark.skipif(not cuda_status()["available"], reason="CUDA GPU runtime unavailable")
def test_cuda_tiled_matmul_matches_numpy() -> None:
    rng = np.random.default_rng(42)
    left = rng.standard_normal((24, 32), dtype=np.float32)
    right = rng.standard_normal((32, 20), dtype=np.float32)

    np.testing.assert_allclose(execute_cuda("matmul", (left, right), 16), left @ right, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not triton_status()["available"], reason="Triton GPU runtime unavailable")
def test_triton_fused_kernel_matches_numpy() -> None:
    values = np.linspace(-1, 1, 128, dtype=np.float32)
    other = values[::-1].copy()
    scale = np.ones_like(values)

    result = run_gpu_benchmark("fused_add_multiply_relu", 128, "triton", 128)

    assert result["numerically_validated"]
