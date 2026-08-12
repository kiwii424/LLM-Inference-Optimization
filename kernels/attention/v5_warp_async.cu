// v5: warp-level execution plus asynchronous copies. One warp owns one query
// row; with 32-key tiles each lane owns exactly one key, so row max and sum
// come from register shuffles instead of shared-memory round trips. K/V tiles
// are double buffered with cp.async on sm80+, so the next tile loads while
// the current one is computed. On devices before sm80 the copy helper falls
// back to a synchronous copy, so only the warp-shuffle change is exercised.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "attn_api.h"
#include "attn_common.cuh"

namespace {

using namespace llmperf;

constexpr int TILE_Q = 8;    // one warp per row
constexpr int TILE_K = 32;   // one lane per key
constexpr int THREADS = TILE_Q * 32;
constexpr int PAD_ELEMS = 8;
constexpr int RS_MAX = D_MAX + PAD_ELEMS;
constexpr int VEC = 8;

static_assert(TILE_K == 32, "one lane per key requires 32-key tiles");

template <typename scalar_t>
struct alignas(32) Smem {
    scalar_t qs[TILE_Q * RS_MAX];
    scalar_t ks[2][TILE_K * RS_MAX];  // double buffered
    scalar_t vs[2][TILE_K * RS_MAX];
};

// Issue the async copy of one K/V tile into the given buffer slot.
template <typename scalar_t>
__device__ void issue_tile_load(scalar_t* dst, const scalar_t* src,
                                int valid_rows, int D, int RS) {
    int chunks_per_row = D / VEC;
    int total = TILE_K * chunks_per_row;
    for (int c = threadIdx.x; c < total; c += THREADS) {
        int r = c / chunks_per_row;
        int off = (c % chunks_per_row) * VEC;
        scalar_t* d_ptr = dst + r * RS + off;
        if (r < valid_rows) {
            cp_async_16(d_ptr, src + (long)r * D + off);
        } else {
            *reinterpret_cast<float4*>(d_ptr) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
}

template <typename scalar_t>
__device__ void load_q_tile(scalar_t* dst, const scalar_t* src, int valid_rows,
                            int D, int RS) {
    int chunks_per_row = D / VEC;
    int total = TILE_Q * chunks_per_row;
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

template <typename scalar_t>
__global__ void warp_kernel(const scalar_t* __restrict__ Q,
                            const scalar_t* __restrict__ K,
                            const scalar_t* __restrict__ V,
                            scalar_t* __restrict__ out,
                            int S_len, int D, float scale, bool causal) {
    __shared__ Smem<scalar_t> sm;
    const int RS = D + PAD_ELEMS;

    int q0 = blockIdx.x * TILE_Q;
    long bh = blockIdx.y;
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int q_global = q0 + warp;

    const scalar_t* k_base = K + bh * S_len * D;
    const scalar_t* v_base = V + bh * S_len * D;

    load_q_tile(sm.qs, Q + (bh * S_len + q0) * D, min(TILE_Q, S_len - q0), D, RS);

    int k_limit = causal ? min(S_len, q0 + TILE_Q) : S_len;
    int n_tiles = ceil_div(k_limit, TILE_K);

    // prologue: bring in tile 0
    issue_tile_load(sm.ks[0], k_base, min(TILE_K, S_len), D, RS);
    issue_tile_load(sm.vs[0], v_base, min(TILE_K, S_len), D, RS);
    cp_async_commit_and_wait_all();
    __syncthreads();

    const scalar_t* q_row = &sm.qs[warp * RS];
    float acc[D_MAX / 32] = {0.f};
    float m_run = -INFINITY;
    float l = 0.f;

    for (int t = 0; t < n_tiles; t++) {
        int buf = t & 1;
        // overlap: issue the next tile before computing on this one
        if (t + 1 < n_tiles) {
            int k_next = (t + 1) * TILE_K;
            issue_tile_load(sm.ks[buf ^ 1], k_base + (long)k_next * D,
                            min(TILE_K, S_len - k_next), D, RS);
            issue_tile_load(sm.vs[buf ^ 1], v_base + (long)k_next * D,
                            min(TILE_K, S_len - k_next), D, RS);
        }

        // score for this lane's key
        int k_global = t * TILE_K + lane;
        float s = -INFINITY;
        bool masked = k_global >= S_len || (causal && k_global > q_global);
        if (!masked) {
            const scalar_t* k_row = &sm.ks[buf][lane * RS];
            float dot = 0.f;
#pragma unroll 8
            for (int d = 0; d < D; d++) {
                dot += float(q_row[d]) * float(k_row[d]);
            }
            s = dot * scale;
        }

        // online update, all reductions in registers
        float m_new = fmaxf(m_run, warp_reduce_max(s));
        float factor = expf(m_run - m_new);
        float p = expf(s - m_new);  // masked lanes: exp(-inf) = 0
        float tile_sum = warp_reduce_sum(p);
        m_run = m_new;
        l = l * factor + tile_sum;

#pragma unroll
        for (int j = 0; j * 32 + lane < D; j++) acc[j] *= factor;
        for (int kk = 0; kk < TILE_K; kk++) {
            float p_k = __shfl_sync(0xffffffff, p, kk);
            const scalar_t* v_row = &sm.vs[buf][kk * RS];
#pragma unroll
            for (int j = 0; j * 32 + lane < D; j++) {
                acc[j] += p_k * float(v_row[j * 32 + lane]);
            }
        }

        cp_async_commit_and_wait_all();
        __syncthreads();  // next buffer fully loaded and visible
    }

    if (q_global < S_len) {
        scalar_t* out_row = out + (bh * S_len + q_global) * D;
        for (int j = 0; j * 32 + lane < D; j++) {
            out_row[j * 32 + lane] = scalar_t(acc[j] / l);
        }
    }
}

}  // namespace

torch::Tensor attn_v5(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal) {
    attn_check_inputs(q, k, v);
    const c10::cuda::CUDAGuard device_guard(q.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    int B = q.size(0), H = q.size(1), S_len = q.size(2), D = q.size(3);
    float scale = 1.f / sqrtf((float)D);

    auto out = torch::empty_like(q);
    dim3 grid(ceil_div(S_len, TILE_Q), B * H);

    AT_DISPATCH_REDUCED_FLOATING_TYPES(q.scalar_type(), "attn_v5", [&] {
        warp_kernel<scalar_t><<<grid, THREADS, 0, stream>>>(
            q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(),
            v.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(),
            S_len, D, scale, causal);
    });
    CUDA_CHECK(cudaGetLastError());
    return out;
}
