"""Bounded CPU workbench for Vercel."""
import os
import ctypes
import tempfile
import threading
import sys
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
os.environ["AUTOFUSE_DATA_DIR"] = tempfile.mkdtemp(prefix="autofuse-")
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
if sys.platform == "linux":
    import app.execution
    native = Path(__file__).resolve().parents[1] / "backend" / "native"
    ctypes.CDLL(str(native / "libgomp.so.1"), mode=ctypes.RTLD_GLOBAL)
    app.execution.__path__.append(str(native))

from app import billing, cloud_gpu, hosted
from app.api.routes import graphs, execution, tuning
from app.tuning import dataset, model
from app.tuning.search import Strategy
from app.core.security import authenticate, check_payload

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://autofuse-ai-theta.vercel.app"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-AutoFuse-Session"],
)


@app.get("/api/v1/health")
def health():
    return {"status": "ok", "service": "AutoFuse AI", "environment": "cpu demo"}


@app.post("/api/v1/graphs/analyze", dependencies=[Depends(authenticate), Depends(check_payload)])
def analyze(request: graphs.GraphRequest):
    if any(any(d < 1 or d > 1024 for d in tensor.shape) for tensor in request.inputs):
        raise HTTPException(422, "Demo dimensions must be between 1 and 1024.")
    return graphs.analyze_graph(request)


protected = [Depends(authenticate), Depends(check_payload)]
app.include_router(execution.router, prefix="/api/v1", dependencies=protected)
app.include_router(billing.router, prefix="/api/v1", dependencies=protected)
app.include_router(cloud_gpu.router, prefix="/api/v1", dependencies=protected)
training = threading.Lock()


@app.get("/api/v1/health/ready", dependencies=protected)
def ready():
    return hosted.readiness()


@app.get("/api/v1/tuning/status", dependencies=protected)
def status():
    train()
    return tuning.tuning_status()


@app.get("/api/v1/tuning/history", dependencies=protected)
def history(limit: int = Query(30, ge=1, le=100)):
    train()
    records = hosted.recent_runs(100) + list(reversed(dataset.load_observations()))
    return {"observations": records[:limit], "total": len(records)}


@app.post("/api/v1/tuning/train", dependencies=protected)
def train():
    """Initialize a fixed, bounded model on real observations."""
    def build():
        import json

        with dataset.DATASET_PATH.open("w", encoding="utf-8") as output:
            for config in hosted.training_configs():
                record = dataset.collect_observation(config, repetitions=3)
                output.write(json.dumps(record, separators=(",", ":")) + "\n")
        tuning.train(tuning.TrainRequest(min_samples=224))

    with training:
        trained = hosted.snapshot(build)
        return {"trained": trained, "model": model.model_status()}


@app.post("/api/v1/tuning/tune/{strategy}", dependencies=protected)
def tune(strategy: Strategy, request: tuning.TuneRequest, http: Request):
    large = request.size > 65536
    if large and not billing.active(billing.session(http)):
        raise HTTPException(402, "Choose Pro under Plans for more than 65,536 elements.")
    if strategy == "ml_guided":
        train()
    result = tuning.run_tuning(strategy, request.model_copy(update={"persist": False}), pro=large)
    if request.persist:
        hosted.recent_runs(1, result["candidates"])
    return result
