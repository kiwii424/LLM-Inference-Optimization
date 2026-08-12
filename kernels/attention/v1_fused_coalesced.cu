// v1: single fused kernel, no score matrix in HBM. One block per query row,
// threads cooperate over head_dim so global loads are coalesced. Softmax is
// two passes over the keys, so K is streamed from HBM twice; each per-key dot
// product ends in a block-wide reduction, which is the bottleneck this
// version exposes.
//
// Cost warning: one block-wide reduction per key, twice over. Runtime grows
// with S * S * barriers, so benchmark this version at small S only.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "attn_api.h"
#include "attn_common.cuh"

namespace {

using namespace llmperf;

template <typename scalar_t>
__global__ void fused_kernel(const scalar_t* __restrict__ Q,
                             const scalar_t* __restrict__ K,
                             const scalar_t* __restrict__ V,
                             scalar_t* __restrict__ out,
                             int S_len, int D, float scale, bool causal) {
    extern __shared__ float scratch[];  // blockDim.x floats for reductions

    int q = blockIdx.x;
    long bh = blockIdx.y;
    int t = threadIdx.x;  // one thread per head_dim element

    const scalar_t* q_row = Q + (bh * S_len + q) * D;
    const scalar_t* k_base = K + bh * S_len * D;
    const scalar_t* v_base = V + bh * S_len * D;

    float q_t = float(q_row[t]) * scale;
    int k_end = causal ? q + 1 : S_len;

    // pass 1: row max
    float m = -INFINITY;
    for (int k = 0; k < k_end; k++) {
        float s = block_reduce_sum(q_t * float(k_base[(long)k * D + t]), scratch);
        m = fmaxf(m, s);
    }

    // pass 2: exp-sum and PV accumulation, keys streamed again
    float l = 0.f;
    float acc = 0.f;
    for (int k = 0; k < k_end; k++) {
        float s = block_reduce_sum(q_t * float(k_base[(long)k * D + t]), scratch);
        float p = expf(s - m);
        l += p;
        acc += p * float(v_base[(long)k * D + t]);
    }

    out[(bh * S_len + q) * D + t] = scalar_t(acc / l);
}

}  // namespace

torch::Tensor attn_v1(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal) {
    attn_check_inputs(q, k, v);
    const c10::cuda::CUDAGuard device_guard(q.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    int B = q.size(0), H = q.size(1), S_len = q.size(2), D = q.size(3);
    TORCH_CHECK((D & (D - 1)) == 0, "v1 needs power-of-two head_dim for its block reduction");
    float scale = 1.f / sqrtf((float)D);

    auto out = torch::empty_like(q);
    dim3 grid(S_len, B * H);
    int smem = D * sizeof(float);

    AT_DISPATCH_REDUCED_FLOATING_TYPES(q.scalar_type(), "attn_v1", [&] {
        fused_kernel<scalar_t><<<grid, D, smem, stream>>>(
            q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(),
            v.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(),
            S_len, D, scale, causal);
    });
    CUDA_CHECK(cudaGetLastError());
    return out;
}
