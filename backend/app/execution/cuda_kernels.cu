// Optional CUDA kernels compiled through CuPy NVRTC when an NVIDIA GPU is present.
#include <cstddef>
#ifndef BLOCK_SIZE
#define BLOCK_SIZE 16
#endif

extern "C" __global__ void tiled_matmul(
    const float* left, const float* right, float* output,
    int rows, int inner, int columns
) {
    __shared__ float left_tile[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float right_tile[BLOCK_SIZE][BLOCK_SIZE];
    const int row = blockIdx.y * BLOCK_SIZE + threadIdx.y;
    const int column = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    float sum = 0.0f;
    for (int offset = 0; offset < inner; offset += BLOCK_SIZE) {
        const int left_column = offset + threadIdx.x;
        const int right_row = offset + threadIdx.y;
        left_tile[threadIdx.y][threadIdx.x] =
            row < rows && left_column < inner ? left[row * inner + left_column] : 0.0f;
        right_tile[threadIdx.y][threadIdx.x] =
            right_row < inner && column < columns ? right[right_row * columns + column] : 0.0f;
        __syncthreads();
        for (int index = 0; index < BLOCK_SIZE; ++index) {
            sum += left_tile[threadIdx.y][index] * right_tile[index][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < rows && column < columns) output[row * columns + column] = sum;
}

#define ELEMENTWISE_BODY(OP) \
    const int index = blockIdx.x * blockDim.x + threadIdx.x; \
    if (index < size) output[index] = (OP);

extern "C" __global__ void add_kernel(const float* a, const float* b, float* output, int size) {
    ELEMENTWISE_BODY(a[index] + b[index])
}
extern "C" __global__ void subtract_kernel(const float* a, const float* b, float* output, int size) {
    ELEMENTWISE_BODY(a[index] - b[index])
}
extern "C" __global__ void multiply_kernel(const float* a, const float* b, float* output, int size) {
    ELEMENTWISE_BODY(a[index] * b[index])
}
extern "C" __global__ void relu_kernel(const float* a, float* output, int size) {
    ELEMENTWISE_BODY(fmaxf(a[index], 0.0f))
}
extern "C" __global__ void absolute_kernel(const float* a, float* output, int size) {
    ELEMENTWISE_BODY(fabsf(a[index]))
}
extern "C" __global__ void fused_add_multiply_relu_kernel(
    const float* a, const float* b, const float* c, float* output, int size
) {
    ELEMENTWISE_BODY(fmaxf((a[index] + b[index]) * c[index], 0.0f))
}
