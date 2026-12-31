from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.core.metrics import render
from app.main import app

client = TestClient(app)


def test_api_key_authentication() -> None:
    settings = get_settings()
    original = settings.api_key
    settings.api_key = "test-secret"
    try:
        assert client.get("/api/v1/execution/capabilities").status_code == 401
        response = client.get("/api/v1/execution/capabilities", headers={"X-API-Key": "test-secret"})
        assert response.status_code == 200
    finally:
        settings.api_key = original


def test_demo_resource_limits() -> None:
    response = client.post("/api/v1/execution/benchmark", json={
        "operation": "add", "size": 65_537, "thread_counts": [1], "repetitions": 1,
    })
    assert response.status_code == 413


def test_live_gpu_requires_connected_worker() -> None:
    response = client.post("/api/v1/execution/gpu/benchmark", json={
        "operation": "add", "size": 128, "backend": "cuda", "repetitions": 1,
    })
    assert response.status_code == 503
    assert "worker" in response.json()["detail"]


def test_metrics_and_security_headers() -> None:
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "autofuse_requests_total" in response.text
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
