# AutoFuse AI Project Instructions

- Work incrementally and make minimal, focused changes.
- Read only files relevant to the current task; do not repeatedly scan the repository.
- Do not regenerate or replace existing working files unnecessarily.
- Run targeted tests after each implementation.
- Avoid unnecessary dependencies and expensive model training.
- Use small workloads and support CPU-only development.
- Never fabricate benchmark results.
- Keep AI/CUDA/kernel optimization and deployment out of Phases 2 and 3.
- Maintain implementation progress in `STATUS.md`.

## Stack

- Backend: Python, FastAPI, NetworkX, NumPy, C++20, CMake, pybind11, OpenMP, XGBoost, Optuna, PostgreSQL, Redis.
- Frontend: Next.js, TypeScript, Tailwind CSS, React Flow.
- Infrastructure: Docker Compose.

## Commands

- Backend tests: `cd backend && .venv/Scripts/python -m pytest`
- C++ extension build: `cd backend && cmake -S cpp -B cpp/build -DPython_EXECUTABLE="$PWD/.venv/Scripts/python.exe" -Dpybind11_DIR="$PWD/.venv/Lib/site-packages/pybind11/share/cmake/pybind11" && cmake --build cpp/build --config Release`
- Small Phase 3 benchmarks: `cd backend && .venv/Scripts/python -m scripts.benchmark_phase3`
- Controlled Phase 6 collection/training: `cd backend && .venv/Scripts/python -m scripts.benchmark_phase6` (runs small real CPU collection and trains once).
- Backend development: `cd backend && .venv/Scripts/python -m uvicorn app.main:app --reload`
- Frontend development: `cd frontend && npm run dev`
- Frontend checks: `cd frontend && npm run lint && npm run build`
- Infrastructure: `docker compose up -d postgres redis`
