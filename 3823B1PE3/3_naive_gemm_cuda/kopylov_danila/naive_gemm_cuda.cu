#include "naive_gemm_cuda.h"

#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>

namespace {

__global__ void NaiveGemmKernel(const float* __restrict__ a,
                                const float* __restrict__ b,
                                float* __restrict__ c,
                                int n) {
    const int col = blockIdx.x * 32 + threadIdx.x;
    const int row0 = (blockIdx.y * 8 + threadIdx.y) * 4;
    if (col >= n || row0 >= n) {
        return;
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 4
    for (int k = 0; k < n; ++k) {
        const float b_val = b[k * n + col];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = row0 + r;
            if (row < n) {
                acc[r] = fmaf(a[row * n + k], b_val, acc[r]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = row0 + r;
        if (row < n) {
            c[row * n + col] = acc[r];
        }
    }
}

struct GemmCudaState {
    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;
    size_t capacity = 0;
    cudaStream_t stream = nullptr;

    void Ensure(size_t total) {
        if (stream == nullptr) {
            cudaStreamCreate(&stream);
        }
        if (total > capacity) {
            if (d_a != nullptr) cudaFree(d_a);
            if (d_b != nullptr) cudaFree(d_b);
            if (d_c != nullptr) cudaFree(d_c);
            const size_t bytes = total * sizeof(float);
            cudaMalloc(&d_a, bytes);
            cudaMalloc(&d_b, bytes);
            cudaMalloc(&d_c, bytes);
            capacity = total;
        }
    }
};

}

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    if (n <= 0) {
        return {};
    }

    static GemmCudaState state;
    const size_t total = static_cast<size_t>(n) * static_cast<size_t>(n);
    const size_t bytes = total * sizeof(float);
    state.Ensure(total);

    cudaMemcpyAsync(state.d_a, a.data(), bytes, cudaMemcpyHostToDevice, state.stream);
    cudaMemcpyAsync(state.d_b, b.data(), bytes, cudaMemcpyHostToDevice, state.stream);

    const dim3 block(32, 8);
    const dim3 grid((n + 31) / 32, (n + 31) / 32);
    NaiveGemmKernel<<<grid, block, 0, state.stream>>>(state.d_a, state.d_b, state.d_c, n);

    std::vector<float> result(total);
    cudaMemcpyAsync(result.data(), state.d_c, bytes, cudaMemcpyDeviceToHost, state.stream);
    cudaStreamSynchronize(state.stream);

    return result;
}
