from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_execution_capabilities() -> None:
    response = client.get("/api/v1/execution/capabilities")

    assert response.status_code == 200
    assert response.json()["openmp_enabled"] is True
    assert "matmul" in response.json()["available_operations"]


def test_benchmark_endpoint_returns_measurements() -> None:
    response = client.post(
        "/api/v1/execution/benchmark",
        json={"operation": "add", "size": 128, "thread_counts": [1, 2], "repetitions": 1},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["input_elements"] == 128
    assert len(body["results"]) == 2
    assert all(result["numpy_validated"] for result in body["results"])
    assert all(result["median_seconds"] > 0 for result in body["results"])


def test_benchmark_endpoint_rejects_invalid_input() -> None:
    response = client.post(
        "/api/v1/execution/benchmark",
        json={"operation": "matmul", "size": 257, "thread_counts": [1]},
    )

    assert response.status_code == 422
    assert "between 1 and 256" in response.json()["detail"]
