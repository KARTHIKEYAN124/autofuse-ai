"""Small optional GPU checks. Never installs packages or fabricates GPU results."""

import json

from app.execution.gpu import gpu_capabilities, run_gpu_benchmark

if __name__ == "__main__":
    print(json.dumps(gpu_capabilities(), indent=2))
    capabilities = gpu_capabilities()
    if capabilities["cuda"]["available"]:
        print(json.dumps(run_gpu_benchmark("matmul", 128, "cuda", 16, repetitions=5), indent=2))
    if capabilities["triton"]["available"]:
        print(json.dumps(run_gpu_benchmark("fused_add_multiply_relu", 65_536, "triton", 256, repetitions=5), indent=2))
    if not capabilities["cuda"]["available"] and not capabilities["triton"]["available"]:
        print(json.dumps(run_gpu_benchmark("fused_add_multiply_relu", 65_536, "auto", 256, repetitions=3), indent=2))
        print("GPU runtime verification pending: no compatible GPU runtime detected.")
