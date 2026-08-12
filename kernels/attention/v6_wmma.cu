// v6 (stretch): tensor cores for the score GEMM. Each of the four warps
// computes a 16x16 tile of Q K^T with wmma fragments (fp32 accumulate); the
// online-softmax update and the PV accumulation stay on the v3 scalar path,
// because rescaling a live wmma accumulator fragment per row is not portable
// across fragment layouts. fp16 only. Same wmma approach as the convolution
// kernels in Applied-Parallel-Programming.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define LLMPERF_NO_WMMA 1
#endif

// mma.h does not declare the nvcuda namespace on pre-sm70 device passes,
// so both the include and the using-directive stay behind the guard.
#ifndef LLMPERF_NO_WMMA
#include <mma.h>
#endif

#include "attn_api.h"
#include "attn_common.cuh"

namespace {

using namespace llmperf;
#ifndef LLMPERF_NO_WMMA
using namespace nvcuda;
#endif

constexpr int TILE_Q = 16;
constexpr int TILE_K = 64;
constexpr int THREADS = 128;  // 4 warps, one 16x16 score tile each
constexpr int ROW_THREADS = THREADS / TILE_Q;
constexpr int PAD_ELEMS = 8;
constexpr int RS_MAX = D_MAX + PAD_ELEMS;
constexpr int VEC = 8;
constexpr int WMMA_T = 16;

struct alignas(32) Smem {
    __half qs[TILE_Q * RS_MAX];
    __half ks[TILE_K * RS_MAX];
    __half vs[TILE_K * RS_MAX];
    float scores[TILE_Q * TILE_K];
    float row_max[TILE_Q];
    float factor[TILE_Q];
    float row_sum[TILE_Q];
};

__device__ void load_tile_vec(__half* dst, const __half* src, int rows,
                              int valid_rows, int D, int RS) {
    int chunks_per_row = D / VEC;
    int total = rows * chunks_per_row;
    for (int c = threadIdx.x; c < total; c += THREADS) {
        int r = c / chunks_per_row;
        int off = (c % chunks_per_row) * VEC;
        float4* d4 = reinterpret_cast<float4*>(dst + r * RS + off);
        if (r < valid_rows) {
            *d4 = *reinterpret_cast<const float4*>(src + (long)r * D + off);
        } else {
            *d4 = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
}

__global__ void wmma_kernel(const __half* __restrict__ Q,
                            const __half* __restrict__ K,
                            const __half* __restrict__ V,
                            __half* __restrict__ out,
                            int S_len, int D, float scale, bool causal) {
#ifndef LLMPERF_NO_WMMA
    __shared__ Smem sm;
    const int RS = D + PAD_ELEMS;

    int q0 = blockIdx.x * TILE_Q;
    long bh = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid / 32;
    int row = tid / ROW_THREADS;
    int lane = tid % ROW_THREADS;
    int q_global = q0 + row;

    const __half* k_base = K + bh * S_len * D;
    const __half* v_base = V + bh * S_len * D;

    load_tile_vec(sm.qs, Q + (bh * S_len + q0) * D, TILE_Q,
                  min(TILE_Q, S_len - q0), D, RS);
    if (tid < TILE_Q) sm.row_max[tid] = -INFINITY;
    __syncthreads();

    int k_limit = causal ? min(S_len, q0 + TILE_Q) : S_len;
    int n_tiles = ceil_div(k_limit, TILE_K);

    float acc[D_MAX / ROW_THREADS] = {0.f};
    float l = 0.f;

    for (int t = 0; t < n_tiles; t++) {
        int k0 = t * TILE_K;
        int k_rows = min(TILE_K, S_len - k0);
        load_tile_vec(sm.ks, k_base + (long)k0 * D, TILE_K, k_rows, D, RS);
        load_tile_vec(sm.vs, v_base + (long)k0 * D, TILE_K, k_rows, D, RS);
        __syncthreads();

        // scores: warp w computes the 16x16 tile for keys [w*16, w*16+16)
        {
            wmma::fragment<wmma::accumulator, WMMA_T, WMMA_T, WMMA_T, float> c_frag;
            wmma::fill_fragment(c_frag, 0.f);
            for (int d0 = 0; d0 < D; d0 += WMMA_T) {
                wmma::fragment<wmma::matrix_a, WMMA_T, WMMA_T, WMMA_T, __half,
                               wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, WMMA_T, WMMA_T, WMMA_T, __half,
                               wmma::col_major> b_frag;
                // A(q, d) = qs[q * RS + d]; B(d, k) = ks[k * RS + d]
                wmma::load_matrix_sync(a_frag, &sm.qs[d0], RS);
                wmma::load_matrix_sync(b_frag, &sm.ks[warp * WMMA_T * RS + d0], RS);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            wmma::store_matrix_sync(&sm.scores[warp * WMMA_T], c_frag, TILE_K,
                                    wmma::mem_row_major);
        }
        __syncthreads();

        // scale and mask, then the v3 online update on the scalar path
        for (int i = tid; i < TILE_Q * TILE_K; i += THREADS) {
            int r = i / TILE_K;
            int kk = i % TILE_K;
            int k_global = k0 + kk;
            bool masked = k_global >= S_len || (causal && k_global > q0 + r);
            sm.scores[i] = masked ? -INFINITY : sm.scores[i] * scale;
        }
        __syncthreads();

        if (tid < TILE_Q) {
            float m_new = sm.row_max[tid];
            for (int kk = 0; kk < TILE_K; kk++) {
                m_new = fmaxf(m_new, sm.scores[tid * TILE_K + kk]);
            }
            sm.factor[tid] = expf(sm.row_max[tid] - m_new);
            sm.row_max[tid] = m_new;
        }
        __syncthreads();

        float f = sm.factor[row];
        float m = sm.row_max[row];
        for (int j = 0; j * ROW_THREADS + lane < D; j++) acc[j] *= f;
        float tile_sum = 0.f;
        for (int kk = 0; kk < TILE_K; kk++) {
            float p = expf(sm.scores[row * TILE_K + kk] - m);
            if (lane == 0) tile_sum += p;
            // torch builds extensions with -D__CUDA_NO_HALF_CONVERSIONS__,
            // so __half needs the explicit conversion intrinsics
            for (int j = 0; j * ROW_THREADS + lane < D; j++) {
                acc[j] += p * __half2float(sm.vs[kk * RS + j * ROW_THREADS + lane]);
            }
        }
        if (lane == 0) l = l * f + tile_sum;
        __syncthreads();
    }

    if (lane == 0) sm.row_sum[row] = l;
    __syncthreads();

    if (q_global < S_len) {
        float l_final = sm.row_sum[row];
        __half* out_row = out + (bh * S_len + q_global) * D;
        for (int j = 0; j * ROW_THREADS + lane < D; j++) {
            out_row[j * ROW_THREADS + lane] = __float2half(acc[j] / l_final);
        }
    }
#endif
}

}  // namespace

torch::Tensor attn_v6(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal) {
    attn_check_inputs(q, k, v);
    const c10::cuda::CUDAGuard device_guard(q.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(q.scalar_type() == torch::kHalf, "v6 is fp16 only");
    int B = q.size(0), H = q.size(1), S_len = q.size(2), D = q.size(3);
    TORCH_CHECK(D % 16 == 0, "v6 needs head_dim divisible by 16");

    int device = q.get_device();
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    TORCH_CHECK(prop.major >= 7, "v6 needs tensor cores (sm70+)");

    float scale = 1.f / sqrtf((float)D);
    auto out = torch::empty_like(q);
    dim3 grid(llmperf::ceil_div(S_len, TILE_Q), B * H);

    wmma_kernel<<<grid, THREADS, 0, stream>>>(
        reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        S_len, D, scale, causal);
    CUDA_CHECK(cudaGetLastError());
    return out;
}
