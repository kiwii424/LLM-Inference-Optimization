// Launcher declarations shared by the version files and bindings.cpp.
// Every version implements out = softmax(Q K^T / sqrt(D) + causal_mask) V
// for Q, K, V of shape [B, H, S, D], half or bfloat16.

#pragma once

#include <torch/extension.h>

torch::Tensor attn_v0(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal);
torch::Tensor attn_v1(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal);
torch::Tensor attn_v2(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal);
torch::Tensor attn_v3(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal);
torch::Tensor attn_v4(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal);
torch::Tensor attn_v4_nopad(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal);
torch::Tensor attn_v5(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal);
torch::Tensor attn_v6(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal);

// Shared input validation used by every launcher.
inline void attn_check_inputs(const torch::Tensor& q, const torch::Tensor& k,
                              const torch::Tensor& v) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "tensors must be on CUDA");
    TORCH_CHECK(q.dim() == 4, "expected [B, H, S, D]");
    TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes(), "Q, K, V shapes must match");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(),
                "tensors must be contiguous");
    TORCH_CHECK(q.scalar_type() == torch::kHalf || q.scalar_type() == torch::kBFloat16,
                "dtype must be float16 or bfloat16");
    TORCH_CHECK(k.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type(),
                "Q, K, V dtypes must match");
    TORCH_CHECK(q.size(2) > 0, "seq_len must be > 0");
    TORCH_CHECK(q.size(3) <= 128, "head_dim must be <= 128");
    TORCH_CHECK(q.size(3) % 8 == 0, "head_dim must be a multiple of 8");
    // gridDim.y carries batch * heads and is capped at 65535
    TORCH_CHECK(q.size(0) * q.size(1) <= 65535, "batch * heads must be <= 65535");
}
