import logging
import time

from fastapi import Depends, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from app.api.routes.code import router as code_router
from app.api.routes.dgfem import router as dgfem_router
from app.api.routes.execution import router as execution_router
from app.api.routes.graphs import router as graphs_router
from app.api.routes.health import router as health_router
from app.api.routes.tuning import router as tuning_router
from app.core.config import get_settings
from app.core.metrics import record, render
from app.core.security import authenticate, check_payload

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="API for automatic GPU kernel optimization.",
)

app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_origin],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
)
app.include_router(health_router, prefix=settings.api_v1_prefix)
protected = [Depends(authenticate), Depends(check_payload)]
app.include_router(graphs_router, prefix=settings.api_v1_prefix, dependencies=protected)
app.include_router(execution_router, prefix=settings.api_v1_prefix, dependencies=protected)
app.include_router(tuning_router, prefix=settings.api_v1_prefix, dependencies=protected)
app.include_router(dgfem_router, prefix=settings.api_v1_prefix, dependencies=protected)
app.include_router(code_router, prefix=settings.api_v1_prefix, dependencies=protected)


@app.middleware("http")
async def monitor_requests(request: Request, call_next) -> Response:
    started = time.perf_counter()
    response = await call_next(request)
    record(request.method, response.status_code, time.perf_counter() - started)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    if settings.environment == "production":
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


@app.get("/metrics", include_in_schema=False)
async def metrics() -> Response:
    return Response(render(), media_type="text/plain; version=0.0.4")


@app.get("/")
async def root() -> dict[str, str]:
    return {"service": settings.app_name, "docs": "/docs"}
