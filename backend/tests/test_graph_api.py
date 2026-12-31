from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_analyze_graph_returns_react_flow_compatible_nodes_and_edges() -> None:
    response = client.post(
        "/api/v1/graphs/analyze",
        json={
            "inputs": [
                {"name": "a", "shape": [2, 3]},
                {"name": "b", "shape": [3, 4]},
            ],
            "expressions": ["c = matmul(a, b)", "output = relu(c)"],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["topological_order"] == ["a", "b", "c", "output"]
    assert body["total_flops"] == 56
    assert body["estimated_memory_bytes"] == 136
    assert body["nodes"][-1]["shape"] == [2, 4]
    assert body["edges"][-1] == {"id": "c->output", "source": "c", "target": "output"}


def test_analyze_graph_returns_validation_error() -> None:
    response = client.post(
        "/api/v1/graphs/analyze",
        json={
            "inputs": [{"name": "a", "shape": [2, 3]}],
            "expressions": ["b = relu(a)", "b = matmul(b, b)"],
        },
    )

    assert response.status_code == 422
    assert "already defined" in response.json()["detail"]


def test_analyze_graph_returns_optimized_graph_and_comparison() -> None:
    response = client.post("/api/v1/graphs/analyze", json={
        "inputs": [
            {"name": "a", "shape": [2, 3], "values": list(range(6))},
            {"name": "b", "shape": [2, 3], "values": list(range(6, 12))},
            {"name": "c", "shape": [2, 3]},
        ],
        "expressions": [
            "folded = add(a, b)", "duplicate = add(b, a)", "scaled = multiply(folded, c)",
            "activated = relu(scaled)", "unused = relu(duplicate)", "output = add(activated, c)",
        ],
        "repetitions": 2,
    })

    assert response.status_code == 200
    body = response.json()
    assert body["optimized"]["nodes"][-1]["operation"] == "fused_elementwise"
    assert body["optimization"]["constant_folded"] == 3
    assert body["optimization"]["common_subexpressions_eliminated"] == 0
    assert body["optimization"]["dead_nodes_eliminated"] == 1
    assert body["comparison"]["numerically_validated"] is True
    assert any(node["id"] == "folded" and node["operation"] == "constant" for node in body["optimized"]["nodes"])


def test_analysis_can_preserve_requested_intermediate() -> None:
    response = client.post("/api/v1/graphs/analyze", json={
        "inputs": [{"name": "a", "shape": [2]}],
        "expressions": ["intermediate = relu(a)", "output = add(intermediate, intermediate)"],
        "outputs": ["intermediate", "output"],
    })

    assert response.status_code == 200
    body = response.json()
    assert body["optimization"]["outputs"] == ["intermediate", "output"]
    assert body["optimized"]["nodes"][-2]["operation"] == "relu"
