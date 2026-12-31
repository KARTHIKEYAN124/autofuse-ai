# AutoFuse AI

**Explore how kernel fusion changes an array program, then measure whether it runs faster.**

[Open the workbench](https://autofuse-ai-theta.vercel.app/dashboard) · [Run a benchmark](https://autofuse-ai-theta.vercel.app/benchmarks) · [View CI results](https://github.com/KARTHIKEYAN124/autofuse-ai/actions/workflows/ci-cd.yml)

AutoFuse AI turns tensor expressions into a dependency graph, combines compatible operations, and checks the optimized output against the original. A separate tuning tool uses XGBoost to rank CPU configurations and benchmarks the candidates to select a winner.

## Try your first workload

1. Open the [workload editor](https://autofuse-ai-theta.vercel.app/workload). Keep the three default 16 × 16 inputs, `a`, `b`, and `bias`.
2. Click **Analyze workload** to run the example below.
3. Use the sidebar to open **Graph visualizer**. Switch between **Original** and **Optimized** to see which operations were combined.
4. Open **Performance comparison**. Check numerical validation before interpreting the timings. A speedup above 1× means the optimized version ran faster in that measurement.

```python
sum = add(a, b)
scaled = multiply(sum, bias)
activated = relu(scaled)
output = add(activated, bias)
```

The editor accepts a restricted expression language. Keep the same tab open as you explore the results. Refreshing clears the current analysis.

## What runs where

| Tool | Execution | What to look for |
| --- | --- | --- |
| Graph visualizer | NetworkX and NumPy on the server | Elementwise fusion, redundant operations, and estimated memory use |
| AI optimization | XGBoost and Optuna on the server | Measured thread configurations for vector addition, independent of the editor workload |
| CPU benchmarks | C++20 and OpenMP through pybind11 | Sequential and multithreaded kernel timings |
| Live GPU / WebGPU | The browser's GPU | Fused add, multiply, and ReLU validated against a CPU reference |
| Cloud CUDA / Triton | Optional NVIDIA worker on Modal | Available only when the hosted gateway is configured and the subscription allows it |

WebGPU timings include submission and readback. CPU kernel timings exclude input generation and validation. Compare runs with the same workload, hardware, and timing scope.

The hosted model was trained on **224 measured CPU configurations** across seven operations, 16 sizes, and two thread counts. Its predictions for larger inputs extrapolate beyond that dataset. The [plans page](https://autofuse-ai-theta.vercel.app/plans) uses Stripe test mode. Basic supports tuning up to 65,536 elements, while sandbox Pro supports vector addition up to 1,000,000 elements.

## Run locally on Windows

Use Python 3.12, Node.js 22, Docker Desktop with Linux containers, CMake, Ninja, and a C++20 compiler with OpenMP. For MSVC, use **Developer PowerShell for Visual Studio** with the Desktop development with C++ workload installed. No NVIDIA GPU is required.

### 1. Start PostgreSQL and Redis

Start Docker Desktop, then run these commands from the repository root.

```powershell
docker compose up -d postgres redis
docker compose ps
```

### 2. Build the CPU extension and start FastAPI

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DPython_EXECUTABLE="$PWD/.venv/Scripts/python.exe" `
  -Dpybind11_DIR="$PWD/.venv/Lib/site-packages/pybind11/share/cmake/pybind11"
cmake --build cpp/build
.\.venv\Scripts\python.exe -m app.db.migrate
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Check [API readiness](http://localhost:8000/api/v1/health/ready) or browse the [interactive API docs](http://localhost:8000/docs).

### 3. Start Next.js

Open another terminal at the repository root.

```powershell
cd frontend
npm ci
npm run dev
```

Open [localhost:3000](http://localhost:3000). The local FastAPI app runs independently of the hosted billing and cloud GPU gateway. See [the environment template](.env.example) for configuration options.

To stop the app, press Ctrl+C in each server terminal and run `docker compose down` from the repository root.

## Development

| Task | Directory | Command |
| --- | --- | --- |
| Run backend tests | `backend` | `.\.venv\Scripts\python.exe -m pytest` |
| Run small CPU benchmarks | `backend` | `.\.venv\Scripts\python.exe -m scripts.benchmark_phase3` |
| Lint the frontend | `frontend` | `npm run lint` |
| Build the frontend | `frontend` | `npm run build` |

Start with the [graph optimizer](backend/app/graph/optimizer.py), [native CPU kernels](backend/cpp/cpu_kernels.cpp), or [tuning strategies](backend/app/tuning/search.py). The [Vercel entry point](api/index.py) connects the hosted workbench to PostgreSQL and Redis. See [STATUS.md](STATUS.md) for implementation notes.
