from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


@pytest.fixture
def unavailable_dependencies():
    connection = AsyncMock()
    connection.execute.side_effect = ConnectionError("Database unavailable")
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=connection)
    context.__aexit__ = AsyncMock(return_value=None)
    engine = MagicMock()
    engine.connect.return_value = context

    redis = MagicMock()
    redis.ping = AsyncMock(side_effect=ConnectionError("Redis unavailable"))
    redis.aclose = AsyncMock()
    return engine, redis


def test_health_check() -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "AutoFuse AI",
        "environment": "development",
    }


def test_root() -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {"service": "AutoFuse AI", "docs": "/docs"}


def test_readiness_without_running_dependencies(unavailable_dependencies) -> None:
    engine, redis = unavailable_dependencies
    with (
        patch("app.api.routes.health.engine", engine),
        patch("app.api.routes.health.Redis.from_url", return_value=redis),
    ):
        response = client.get("/api/v1/health/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "degraded",
        "service": "AutoFuse AI",
        "checks": {
            "database": {"status": "unavailable"},
            "redis": {"status": "unavailable"},
        },
    }
