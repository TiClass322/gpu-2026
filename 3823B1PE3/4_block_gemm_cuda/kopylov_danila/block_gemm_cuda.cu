#include "block_gemm_cuda.h"

#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>
#include <thread>

namespace {

__global__ void BlockGemmSmallKernel(const float* __restrict__ a,
                                     const float* __restrict__ b,
                                     float* __restrict__ c,
                                     int n) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * 16 + ty;
    const int col = blockIdx.x * 16 + tx;

    float acc = 0.0f;
    for (int t = 0; t < n; t += 16) {
        As[ty][tx] = (row < n && t + tx < n) ? a[row * n + t + tx] : 0.0f;
        Bs[ty][tx] = (t + ty < n && col < n) ? b[(t + ty) * n + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc = fmaf(As[ty][k], Bs[k][tx], acc);
        }
        __syncthreads();
    }

    if (row < n && col < n) {
        c[row * n + col] = acc;
    }
}

__global__ void BlockGemmFastKernel(const float* __restrict__ a,
                                    const float* __restrict__ b,
                                    float* __restrict__ c,
                                    int n) {
    __shared__ float As[8][128];
    __shared__ float Bs[8][128];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int block_row = blockIdx.y * 128;
    const int block_col = blockIdx.x * 128;

    const int a_row = tid >> 1;
    const int a_col = (tid & 1) << 2;
    const int b_row = tid >> 5;
    const int b_col = (tid & 31) << 2;

    float acc[8][8] = {};

    for (int k = 0; k < n; k += 8) {
        const float4 a4 = reinterpret_cast<const float4*>(
            &a[(block_row + a_row) * n + k + a_col])[0];
        As[a_col + 0][a_row] = a4.x;
        As[a_col + 1][a_row] = a4.y;
        As[a_col + 2][a_row] = a4.z;
        As[a_col + 3][a_row] = a4.w;

        const float4 b4 = reinterpret_cast<const float4*>(
            &b[(k + b_row) * n + block_col + b_col])[0];
        reinterpret_cast<float4*>(&Bs[b_row][b_col])[0] = b4;

        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const float4 ra0 = reinterpret_cast<const float4*>(&As[kk][ty * 8])[0];
            const float4 ra1 = reinterpret_cast<const float4*>(&As[kk][ty * 8 + 4])[0];
            const float reg_a[8] = {ra0.x, ra0.y, ra0.z, ra0.w, ra1.x, ra1.y, ra1.z, ra1.w};

            const float4 rb0 = reinterpret_cast<const float4*>(&Bs[kk][tx * 4])[0];
            const float4 rb1 = reinterpret_cast<const float4*>(&Bs[kk][tx * 4 + 64])[0];

            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const float av = reg_a[m];
                acc[m][0] = fmaf(av, rb0.x, acc[m][0]);
                acc[m][1] = fmaf(av, rb0.y, acc[m][1]);
                acc[m][2] = fmaf(av, rb0.z, acc[m][2]);
                acc[m][3] = fmaf(av, rb0.w, acc[m][3]);
                acc[m][4] = fmaf(av, rb1.x, acc[m][4]);
                acc[m][5] = fmaf(av, rb1.y, acc[m][5]);
                acc[m][6] = fmaf(av, rb1.z, acc[m][6]);
                acc[m][7] = fmaf(av, rb1.w, acc[m][7]);
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int row = block_row + ty * 8 + m;
        reinterpret_cast<float4*>(&c[row * n + block_col + tx * 4])[0] =
            make_float4(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
        reinterpret_cast<float4*>(&c[row * n + block_col + tx * 4 + 64])[0] =
            make_float4(acc[m][4], acc[m][5], acc[m][6], acc[m][7]);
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

    std::vector<float> result;
    if (n >= 256) {
        std::thread alloc_thread([&]() { result.resize(total); });
        cudaMemcpyAsync(state.d_a, a.data(), bytes, cudaMemcpyHostToDevice, state.stream);
        cudaMemcpyAsync(state.d_b, b.data(), bytes, cudaMemcpyHostToDevice, state.stream);
        const dim3 block(16, 16);
        const dim3 grid(n / 128, n / 128);
        BlockGemmFastKernel<<<grid, block, 0, state.stream>>>(state.d_a, state.d_b, state.d_c, n);
        alloc_thread.join();
    } else {
        cudaMemcpyAsync(state.d_a, a.data(), bytes, cudaMemcpyHostToDevice, state.stream);
        cudaMemcpyAsync(state.d_b, b.data(), bytes, cudaMemcpyHostToDevice, state.stream);
        if (n >= 128) {
            const dim3 block(16, 16);
            const dim3 grid(n / 128, n / 128);
            BlockGemmFastKernel<<<grid, block, 0, state.stream>>>(state.d_a, state.d_b, state.d_c, n);
        } else {
            const dim3 block(16, 16);
            const dim3 grid((n + 15) / 16, (n + 15) / 16);
            BlockGemmSmallKernel<<<grid, block, 0, state.stream>>>(state.d_a, state.d_b, state.d_c, n);
        }
        result.resize(total);
    }

    cudaMemcpyAsync(result.data(), state.d_c, bytes, cudaMemcpyDeviceToHost, state.stream);
    cudaStreamSynchronize(state.stream);

    return result;
}
