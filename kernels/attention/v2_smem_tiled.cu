// v2: K/V tiles staged in shared memory so each loaded key is reused by all
// 16 query rows of the block. Softmax is still two passes, so every K tile is
// streamed from HBM twice. Tiles are kept in the input dtype (2 bytes) to fit
// the 48 KB static shared memory budget; occupancy is now limited by shared
// memory, which is the bottleneck this version exposes.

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
constexpr int ROW_THREADS = THREADS / TILE_Q;  // 8 threads share one query row

template <typename scalar_t>
struct Smem {
    scalar_t qs[TILE_Q * D_MAX];
    scalar_t ks[TILE_K * D_MAX];
    scalar_t vs[TILE_K * D_MAX];
    float scores[TILE_Q * TILE_K];
    float row_max[TILE_Q];
    float row_sum[TILE_Q];
};

// Cooperative copy of `rows` contiguous rows of width D into a tile buffer.
// Rows are contiguous in global memory, so the copy is flat and coalesced.
template <typename scalar_t>
__device__ void load_tile(scalar_t* dst, const scalar_t* src, int rows,
                          int valid_rows, int D) {
    int total = rows * D;
    int valid = valid_rows * D;
    for (int i = threadIdx.x; i < total; i += THREADS) {
        dst[i] = i < valid ? src[i] : scalar_t(0.f);
    }
}

// Scores for the current tile: thread (row = tid/8, lane = tid%8) computes
// the keys lane, lane+8, ... of its row.
template <typename scalar_t>
__device__ void tile_scores(Smem<scalar_t>& sm, int D, float scale,
                            int q_global, int k0, int S_len, bool causal) {
    int row = threadIdx.x / ROW_THREADS;
    int lane = threadIdx.x % ROW_THREADS;
    const scalar_t* q_row = &sm.qs[row * D];  // tiles are stored flat at width D
    for (int kk = lane; kk < TILE_K; kk += ROW_THREADS) {
        int k_global = k0 + kk;
        float s = -INFINITY;
        bool masked = k_global >= S_len || (causal && k_global > q_global);
        if (!masked) {
            const scalar_t* k_row = &sm.ks[kk * D];
            float acc = 0.f;
            for (int d = 0; d < D; d++) {
                acc += float(q_row[d]) * float(k_row[d]);
            }
            s = acc * scale;
        }
        sm.scores[row * TILE_K + kk] = s;
    }
}

template <typename scalar_t>
__global__ void tiled_kernel(const scalar_t* __restrict__ Q,
                             const scalar_t* __restrict__ K,
                             const scalar_t* __restrict__ V,
                             scalar_t* __restrict__ out,
                             int S_len, int D, float scale, bool causal) {
    __shared__ Smem<scalar_t> sm;

    int q0 = blockIdx.x * TILE_Q;
    long bh = blockIdx.y;
    int tid = threadIdx.x;
    int row = tid / ROW_THREADS;
    int lane = tid % ROW_THREADS;
    int q_global = q0 + row;

    const scalar_t* q_base = Q + (bh * S_len + q0) * D;
    const scalar_t* k_base = K + bh * S_len * D;
    const scalar_t* v_base = V + bh * S_len * D;

    int q_rows = min(TILE_Q, S_len - q0);
    load_tile(sm.qs, q_base, TILE_Q, q_rows, D);
    if (tid < TILE_Q) {
        sm.row_max[tid] = -INFINITY;
        sm.row_sum[tid] = 0.f;
    }
    __syncthreads();

    int n_tiles = ceil_div(S_len, TILE_K);

    // pass 1: row maxima over all tiles
    for (int t = 0; t < n_tiles; t++) {
        int k0 = t * TILE_K;
        load_tile(sm.ks, k_base + (long)k0 * D, TILE_K, min(TILE_K, S_len - k0), D);
        __syncthreads();
        tile_scores(sm, D, scale, q_global, k0, S_len, causal);
        __syncthreads();
        if (tid < TILE_Q) {
            float m = sm.row_max[tid];
            for (int kk = 0; kk < TILE_K; kk++) {
                m = fmaxf(m, sm.scores[tid * TILE_K + kk]);
            }
            sm.row_max[tid] = m;
        }
        __syncthreads();
    }

    // pass 2: exp-sum and PV accumulation, K streamed again plus V
    // thread (row, lane) accumulates dims lane, lane+8, ... of its row
    float acc[D_MAX / ROW_THREADS] = {0.f};
    float l_partial = 0.f;
    for (int t = 0; t < n_tiles; t++) {
        int k0 = t * TILE_K;
        int k_rows = min(TILE_K, S_len - k0);
        load_tile(sm.ks, k_base + (long)k0 * D, TILE_K, k_rows, D);
        load_tile(sm.vs, v_base + (long)k0 * D, TILE_K, k_rows, D);
        __syncthreads();
        tile_scores(sm, D, scale, q_global, k0, S_len, causal);
        __syncthreads();

        float m = sm.row_max[row];
        for (int kk = 0; kk < TILE_K; kk++) {
            float p = expf(sm.scores[row * TILE_K + kk] - m);
            if (lane == 0) l_partial += p;
            for (int j = 0; j * ROW_THREADS + lane < D; j++) {
                acc[j] += p * float(sm.vs[kk * D + j * ROW_THREADS + lane]);
            }
        }
        __syncthreads();
    }

    if (lane == 0) sm.row_sum[row] = l_partial;
    __syncthreads();

    if (q_global < S_len) {
        float l = sm.row_sum[row];
        scalar_t* out_row = out + (bh * S_len + q_global) * D;
        for (int j = 0; j * ROW_THREADS + lane < D; j++) {
            out_row[j * ROW_THREADS + lane] = scalar_t(acc[j] / l);
        }
    }
}

}  // namespace

torch::Tensor attn_v2(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal) {
    attn_check_inputs(q, k, v);
    const c10::cuda::CUDAGuard device_guard(q.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    int B = q.size(0), H = q.size(1), S_len = q.size(2), D = q.size(3);
    float scale = 1.f / sqrtf((float)D);

    auto out = torch::empty_like(q);
    dim3 grid(llmperf::ceil_div(S_len, TILE_Q), B * H);

    AT_DISPATCH_REDUCED_FLOATING_TYPES(q.scalar_type(), "attn_v2", [&] {
        tiled_kernel<scalar_t><<<grid, THREADS, 0, stream>>>(
            q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(),
            v.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(),
            S_len, D, scale, causal);
    });
    CUDA_CHECK(cudaGetLastError());
    return out;
}
