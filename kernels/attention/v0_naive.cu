// v0: naive baseline. Three separate kernels; the full score matrix
// S = Q K^T / sqrt(D) is written to HBM in fp32, softmaxed in place, then
// multiplied with V. Runtime and VRAM both scale with S^2.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "attn_api.h"
#include "attn_common.cuh"

namespace {

using llmperf::ceil_div;

// One thread per score element (b, h, q, k).
template <typename scalar_t>
__global__ void scores_kernel(const scalar_t* __restrict__ Q,
                              const scalar_t* __restrict__ K,
                              float* S, int B, int H, int S_len, int D,
                              float scale, bool causal) {
    long idx = blockIdx.x * (long)blockDim.x + threadIdx.x;
    long total = (long)B * H * S_len * S_len;
    if (idx >= total) return;

    int k = idx % S_len;
    int q = (idx / S_len) % S_len;
    long bh = idx / ((long)S_len * S_len);

    if (causal && k > q) {
        S[idx] = -INFINITY;
        return;
    }

    const scalar_t* q_row = Q + (bh * S_len + q) * D;
    const scalar_t* k_row = K + (bh * S_len + k) * D;
    float acc = 0.f;
    for (int d = 0; d < D; d++) {
        acc += float(q_row[d]) * float(k_row[d]);
    }
    S[idx] = acc * scale;
}

// One thread per row: max, exp, normalize, all in place.
__global__ void softmax_kernel(float* S, int B, int H, int S_len) {
    long row = blockIdx.x * (long)blockDim.x + threadIdx.x;
    long rows = (long)B * H * S_len;
    if (row >= rows) return;

    float* s = S + row * S_len;
    float m = -INFINITY;
    for (int k = 0; k < S_len; k++) m = fmaxf(m, s[k]);
    float l = 0.f;
    for (int k = 0; k < S_len; k++) {
        float p = expf(s[k] - m);
        s[k] = p;
        l += p;
    }
    for (int k = 0; k < S_len; k++) s[k] /= l;
}

// One thread per output element (b, h, q, d).
template <typename scalar_t>
__global__ void pv_kernel(const float* __restrict__ P,
                          const scalar_t* __restrict__ V,
                          scalar_t* out, int B, int H, int S_len, int D) {
    long idx = blockIdx.x * (long)blockDim.x + threadIdx.x;
    long total = (long)B * H * S_len * D;
    if (idx >= total) return;

    int d = idx % D;
    int q = (idx / D) % S_len;
    long bh = idx / ((long)D * S_len);

    const float* p_row = P + (bh * S_len + q) * S_len;
    const scalar_t* v_base = V + bh * S_len * D + d;
    float acc = 0.f;
    for (int k = 0; k < S_len; k++) {
        acc += p_row[k] * float(v_base[(long)k * D]);
    }
    out[idx] = scalar_t(acc);
}

}  // namespace

torch::Tensor attn_v0(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal) {
    attn_check_inputs(q, k, v);
    const c10::cuda::CUDAGuard device_guard(q.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    int B = q.size(0), H = q.size(1), S_len = q.size(2), D = q.size(3);
    float scale = 1.f / sqrtf((float)D);

    // the whole point of v0: the score matrix is materialized, so memory
    // grows with S^2 and the baseline runs out of VRAM long before the
    // later versions do
    int64_t score_bytes = (int64_t)B * H * S_len * S_len * 4;
    TORCH_CHECK(score_bytes < (int64_t)8 << 30,
                "v0 would allocate ", score_bytes >> 20,
                " MiB for the score matrix; use a smaller shape for the baseline");

    auto scores = torch::empty({B, H, S_len, S_len},
                               q.options().dtype(torch::kFloat32));
    auto out = torch::empty_like(q);

    const int threads = 256;
    long n_scores = (long)B * H * S_len * S_len;
    long n_rows = (long)B * H * S_len;
    long n_out = (long)B * H * S_len * D;

    AT_DISPATCH_REDUCED_FLOATING_TYPES(q.scalar_type(), "attn_v0", [&] {
        scores_kernel<scalar_t><<<ceil_div(n_scores, (long)threads), threads, 0, stream>>>(
            q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(),
            scores.data_ptr<float>(), B, H, S_len, D, scale, causal);
        softmax_kernel<<<ceil_div(n_rows, (long)threads), threads, 0, stream>>>(
            scores.data_ptr<float>(), B, H, S_len);
        pv_kernel<scalar_t><<<ceil_div(n_out, (long)threads), threads, 0, stream>>>(
            scores.data_ptr<float>(), v.data_ptr<scalar_t>(),
            out.data_ptr<scalar_t>(), B, H, S_len, D);
    });
    CUDA_CHECK(cudaGetLastError());
    return out;
}
