from pathlib import Path

from fastapi import APIRouter

router = APIRouter(prefix="/code", tags=["code"])


@router.get("/cuda")
def cuda_source() -> dict:
    path = Path(__file__).resolve().parents[2] / "execution" / "cuda_kernels.cu"
    return {
        "filename": "cuda_kernels.cu",
        "language": "cuda",
        "source": path.read_text(encoding="utf-8"),
        "status": "Source only; runtime verification depends on compatible NVIDIA hardware.",
    }
