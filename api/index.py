"""Read-only public demo using the existing graph engine."""
import sys
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.api.routes import graphs
from app.core.security import authenticate, check_payload

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://autofuse-ai-theta.vercel.app"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/api/v1/health")
def health():
    return {"status": "ok", "service": "AutoFuse AI", "environment": "graph demo"}


@app.post("/api/v1/graphs/analyze", dependencies=[Depends(authenticate), Depends(check_payload)])
def analyze(request: graphs.GraphRequest):
    if any(any(d < 1 or d > 1024 for d in tensor.shape) for tensor in request.inputs):
        raise HTTPException(422, "Demo dimensions must be between 1 and 1024.")
    return graphs.analyze_graph(request)


@app.api_route("/api/v1/{path:path}", methods=["GET", "POST"])
def unavailable(path: str):
    raise HTTPException(503, "This feature requires the full local AutoFuse backend.")
