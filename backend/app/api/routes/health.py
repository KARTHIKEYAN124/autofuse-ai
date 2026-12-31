from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel
from redis.asyncio import Redis
from sqlalchemy import text

from app.core.config import get_settings
from app.db.database import engine

router = APIRouter(prefix="/health", tags=["health"])
settings = get_settings()


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    environment: str


class DependencyHealth(BaseModel):
    status: Literal["ok", "unavailable"]


class ReadinessResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    checks: dict[str, DependencyHealth]


@router.get("", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        environment=settings.environment,
    )


@router.get("/ready", response_model=ReadinessResponse)
async def readiness_check() -> ReadinessResponse:
    checks: dict[str, DependencyHealth] = {}

    try:
        async with engine.connect() as connection:
            await connection.execute(text("SELECT 1"))
        checks["database"] = DependencyHealth(status="ok")
    except Exception:
        checks["database"] = DependencyHealth(status="unavailable")

    redis = Redis.from_url(
        settings.redis_url,
        socket_connect_timeout=1,
        socket_timeout=1,
    )
    try:
        await redis.ping()
        checks["redis"] = DependencyHealth(status="ok")
    except Exception:
        checks["redis"] = DependencyHealth(status="unavailable")
    finally:
        await redis.aclose()

    return ReadinessResponse(
        status=(
            "ok"
            if all(check.status == "ok" for check in checks.values())
            else "degraded"
        ),
        service=settings.app_name,
        checks=checks,
    )
