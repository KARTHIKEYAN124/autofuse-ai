"""Run the deliberately small Phase 3 benchmark suite and record raw results."""

import json
import platform
from pathlib import Path

from app.execution.benchmarks import run_benchmark

CASES = [
    ("matmul", 128),
    ("add", 1_000_000),
    ("subtract", 1_000_000),
    ("multiply", 1_000_000),
    ("relu", 1_000_000),
    ("absolute", 1_000_000),
    ("reduce_sum", 1_000_000),
]

if __name__ == "__main__":
    measurements = [run_benchmark(operation, size, [1, 2, 4], repetitions=5) for operation, size in CASES]
    output = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "measurements": measurements,
    }
    path = Path(__file__).with_name("phase3_results.json")
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    for result in measurements:
        timings = ", ".join(
            f"{item['threads']}T={item['median_seconds'] * 1000:.3f}ms"
            for item in result["results"]
        )
        print(f"{result['operation']}: {timings}; NumPy validated")
    print(f"Raw results: {path}")
