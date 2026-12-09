#include "block_gemm_cuda.h"

#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>

namespace {

constexpr int TILE = 32;

__global__ void BlockGemmKernel(const float* __restrict__ a,
                                const float* __restrict__ b,
                                float* __restrict__ c,
                                int n) {
    __shared__ float As[TILE][TILE + 1];
    __shared__ float Bs[TILE][TILE + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int block_row = blockIdx.y * TILE;
    const int col = blockIdx.x * TILE + tx;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int t = 0; t < n; t += TILE) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int local_r = ty + r * 8;
            const int a_row = block_row + local_r;
            const int a_col = t + tx;
            As[local_r][tx] = (a_row < n && a_col < n) ? a[a_row * n + a_col] : 0.0f;

            const int b_row = t + local_r;
            Bs[local_r][tx] = (b_row < n && col < n) ? b[b_row * n + col] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            const float b_val = Bs[k][tx];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc[r] = fmaf(As[ty + r * 8][k], b_val, acc[r]);
            }
        }
        __syncthreads();
    }

    if (col < n) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = block_row + ty + r * 8;
            if (row < n) {
                c[row * n + col] = acc[r];
            }
        }
    }
}

struct BlockGemmState {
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

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    if (n <= 0) {
        return {};
    }

    static BlockGemmState state;
    const size_t total = static_cast<size_t>(n) * static_cast<size_t>(n);
    const size_t bytes = total * sizeof(float);
    state.Ensure(total);

    cudaMemcpyAsync(state.d_a, a.data(), bytes, cudaMemcpyHostToDevice, state.stream);
    cudaMemcpyAsync(state.d_b, b.data(), bytes, cudaMemcpyHostToDevice, state.stream);

    const dim3 block(32, 8);
    const dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);
    BlockGemmKernel<<<grid, block, 0, state.stream>>>(state.d_a, state.d_b, state.d_c, n);

    std::vector<float> result(total);
    cudaMemcpyAsync(result.data(), state.d_c, bytes, cudaMemcpyDeviceToHost, state.stream);
    cudaStreamSynchronize(state.stream);

    return result;
}
