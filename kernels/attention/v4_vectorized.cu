// v4: memory micro-optimizations on top of the v3 recurrence.
// Tile loads move 16 bytes per instruction (8 fp16 values), inner loops are
// unrolled, and shared memory rows get 8 elements of padding so threads
// walking different rows stop landing on the same bank. attn_v4_nopad is the
// same kernel with padding off; the measured difference is the ablation
// evidence for the bank-conflict claim.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "attn_api.h"
#include "attn_common.cuh"

namespace {

using namespace llmperf;

constexpr int TILE_Q = 16;
constexpr int TILE_K = 64;
constexpr int THREADS = 128;
constexpr int ROW_THREADS = THREADS / TILE_Q;
constexpr int PAD_ELEMS = 8;      // 16 bytes, keeps rows 16B-aligned
constexpr int RS_MAX = D_MAX + PAD_ELEMS;
constexpr int VEC = 8;            // scalar_t elements per 16B load

template <typename scalar_t>
struct alignas(32) Smem {
    scalar_t qs[TILE_Q * RS_MAX];
    scalar_t ks[TILE_K * RS_MAX];
    scalar_t vs[TILE_K * RS_MAX];
    float scores[TILE_Q * TILE_K];
    float row_max[TILE_Q];
    float factor[TILE_Q];
    float row_sum[TILE_Q];
};

// 16B-vectorized tile copy; rows beyond valid_rows are zero-filled.
template <typename scalar_t>
__device__ void load_tile_vec(scalar_t* dst, const scalar_t* src, int rows,
                              int valid_rows, int D, int RS) {
    int chunks_per_row = D / VEC;
    int total = rows * chunks_per_row;
    float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int c = threadIdx.x; c < total; c += THREADS) {
        int r = c / chunks_per_row;
        int off = (c % chunks_per_row) * VEC;
        float4* d4 = reinterpret_cast<float4*>(dst + r * RS + off);
        if (r < valid_rows) {
            *d4 = *reinterpret_cast<const float4*>(src + (long)r * D + off);
        } else {
            *d4 = zero;
        }
    }
}

template <typename scalar_t>
__device__ void tile_scores(Smem<scalar_t>& sm, int D, int RS, float scale,
                            int q_global, int k0, int S_len, bool causal) {
    int row = threadIdx.x / ROW_THREADS;
    int lane = threadIdx.x % ROW_THREADS;
    const scalar_t* q_row = &sm.qs[row * RS];
    for (int kk = lane; kk < TILE_K; kk += ROW_THREADS) {
        int k_global = k0 + kk;
        float s = -INFINITY;
        bool masked = k_global >= S_len || (causal && k_global > q_global);
        if (!masked) {
            const scalar_t* k_row = &sm.ks[kk * RS];
            float acc = 0.f;
#pragma unroll 8
            for (int d = 0; d < D; d++) {
                acc += float(q_row[d]) * float(k_row[d]);
            }
            s = acc * scale;
        }
        sm.scores[row * TILE_K + kk] = s;
    }
}

template <typename scalar_t, bool PAD>
__global__ void vec_kernel(const scalar_t* __restrict__ Q,
                           const scalar_t* __restrict__ K,
                           const scalar_t* __restrict__ V,
                           scalar_t* __restrict__ out,
                           int S_len, int D, float scale, bool causal) {
    __shared__ Smem<scalar_t> sm;
    const int RS = D + (PAD ? PAD_ELEMS : 0);

    int q0 = blockIdx.x * TILE_Q;
    long bh = blockIdx.y;
    int tid = threadIdx.x;
    int row = tid / ROW_THREADS;
    int lane = tid % ROW_THREADS;
    int q_global = q0 + row;

    const scalar_t* k_base = K + bh * S_len * D;
    const scalar_t* v_base = V + bh * S_len * D;

    int q_rows = min(TILE_Q, S_len - q0);
    load_tile_vec(sm.qs, Q + (bh * S_len + q0) * D, TILE_Q, q_rows, D, RS);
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
        tile_scores(sm, D, RS, scale, q_global, k0, S_len, causal);
        __syncthreads();

        if (tid < TILE_Q) {
            float m_new = sm.row_max[tid];
#pragma unroll 8
            for (int kk = 0; kk < TILE_K; kk++) {
                m_new = fmaxf(m_new, sm.scores[tid * TILE_K + kk]);
            }
            sm.factor[tid] = expf(sm.row_max[tid] - m_new);
            sm.row_max[tid] = m_new;
        }
        __syncthreads();

        float f = sm.factor[row];
        float m = sm.row_max[row];
#pragma unroll
        for (int j = 0; j * ROW_THREADS + lane < D; j++) acc[j] *= f;
        float tile_sum = 0.f;
        for (int kk = 0; kk < TILE_K; kk++) {
            float p = expf(sm.scores[row * TILE_K + kk] - m);
            if (lane == 0) tile_sum += p;
#pragma unroll
            for (int j = 0; j * ROW_THREADS + lane < D; j++) {
                acc[j] += p * float(sm.vs[kk * RS + j * ROW_THREADS + lane]);
            }
        }
        if (lane == 0) l = l * f + tile_sum;
        __syncthreads();
    }

    if (lane == 0) sm.row_sum[row] = l;
    __syncthreads();

    if (q_global < S_len) {
        float l_final = sm.row_sum[row];
        scalar_t* out_row = out + (bh * S_len + q_global) * D;
        for (int j = 0; j * ROW_THREADS + lane < D; j++) {
            out_row[j * ROW_THREADS + lane] = scalar_t(acc[j] / l_final);
        }
    }
}

template <bool PAD>
torch::Tensor run_v4(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal) {
    attn_check_inputs(q, k, v);
    const c10::cuda::CUDAGuard device_guard(q.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    int B = q.size(0), H = q.size(1), S_len = q.size(2), D = q.size(3);
    float scale = 1.f / sqrtf((float)D);

    auto out = torch::empty_like(q);
    dim3 grid(ceil_div(S_len, TILE_Q), B * H);

    AT_DISPATCH_REDUCED_FLOATING_TYPES(q.scalar_type(), "attn_v4", [&] {
        vec_kernel<scalar_t, PAD><<<grid, THREADS, 0, stream>>>(
            q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(),
            v.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(),
            S_len, D, scale, causal);
    });
    CUDA_CHECK(cudaGetLastError());
    return out;
}

}  // namespace

torch::Tensor attn_v4(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal) {
    return run_v4<true>(q, k, v, causal);
}

torch::Tensor attn_v4_nopad(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal) {
    return run_v4<false>(q, k, v, causal);
}
