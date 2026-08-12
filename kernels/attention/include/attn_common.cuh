// Shared helpers for the attention kernel ladder.
// All kernels use the same contract: Q, K, V are [B, H, S, D] contiguous,
// half or bfloat16, fp32 accumulation, output in the input dtype.
// Include torch/extension.h before this header; CUDA_CHECK uses TORCH_CHECK.

#pragma once

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cmath>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        TORCH_CHECK(err__ == cudaSuccess, "CUDA error: ",                      \
                    cudaGetErrorString(err__));                                \
    } while (0)

namespace llmperf {

constexpr int D_MAX = 128;  // shared memory tiles are sized for this

template <typename T>
__host__ __device__ inline T ceil_div(T a, T b) { return (a + b - 1) / b; }

// Block-wide reduction through shared memory. All threads receive the result.
// Requires a power-of-two blockDim.x; scratch must hold blockDim.x floats.
__device__ inline float block_reduce_max(float val, float* scratch) {
    int tid = threadIdx.x;
    scratch[tid] = val;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            scratch[tid] = fmaxf(scratch[tid], scratch[tid + stride]);
        }
        __syncthreads();
    }
    float out = scratch[0];
    __syncthreads();
    return out;
}

__device__ inline float block_reduce_sum(float val, float* scratch) {
    int tid = threadIdx.x;
    scratch[tid] = val;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            scratch[tid] += scratch[tid + stride];
        }
        __syncthreads();
    }
    float out = scratch[0];
    __syncthreads();
    return out;
}

// Warp-level reductions (v5+). Full-warp mask; result in every lane.
__device__ inline float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ inline float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

// 16-byte async copy global -> shared on sm80+, synchronous fallback below.
__device__ inline void cp_async_16(void* dst_smem, const void* src_gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                 :
                 : "r"(smem_addr), "l"(src_gmem)
                 : "memory");
#else
    *reinterpret_cast<float4*>(dst_smem) =
        *reinterpret_cast<const float4*>(src_gmem);
#endif
}

__device__ inline void cp_async_commit_and_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

}  // namespace llmperf
