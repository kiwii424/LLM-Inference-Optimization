# Attention kernel ladder

Scaled dot-product attention, out = softmax(Q K^T / sqrt(D) + mask) V, for [B, H, S, D] tensors in fp16 or bf16 with fp32 accumulation. Seven versions; each one removes a single named bottleneck, so once they run, the version-to-version deltas show where the time went.

**None of these kernels has been compiled yet.** They were written on a Mac with no CUDA toolchain, reviewed by hand, and the first build happens at pod preflight. Every Outcome below is empty for that reason.

| Version | Change | Bottleneck it removes | Outcome |
| ------- | ------ | --------------------- | ------- |
| [v0](v0_naive.cu) | Three kernels, score matrix in HBM (fp32) | baseline | TBD (pending GPU) |
| [v1](v1_fused_coalesced.cu) | One fused kernel, coalesced loads, two-pass softmax | O(S^2) HBM round trip for the score matrix | TBD (pending GPU) |
| [v2](v2_smem_tiled.cu) | K/V tiles in shared memory, reused by 16 query rows | redundant global reads of K/V per query row | TBD (pending GPU) |
| [v3](v3_online_softmax.cu) | Online softmax, single pass, causal tile skip | second key pass; K/V now stream from HBM once | TBD (pending GPU) |
| [v4](v4_vectorized.cu) | 16-byte vector loads, unrolling, smem row padding | shared-memory bank conflicts, load instruction count | TBD (pending GPU) |
| [v5](v5_warp_async.cu) | Warp-per-row with shuffle reductions, cp.async double buffering (sm80+) | reduction round trips through smem, no load/compute overlap | TBD (pending GPU) |
| [v6](v6_wmma.cu) | Tensor-core score GEMM (fp16 only, stretch) | scalar FMA throughput on the QK^T GEMM | TBD (pending GPU) |

Notes.

- attn_v4_nopad is v4 with padding disabled. The v4 vs v4_nopad delta is the measured cost of bank conflicts, which means the claim survives even if the pod blocks profiler counters.
- Before sm80 the copy helper is synchronous, so v5 only tests the warp-shuffle change.
- v6 keeps the softmax and PV on the scalar path: rescaling a live wmma accumulator fragment row by row depends on the fragment layout, which is not portable. Full-wmma PV is future work.
- The version files repeat their tile helpers on purpose: each file is meant to be readable on its own, and diffing neighbors shows exactly what one rung changed.

Shape limits, all enforced with TORCH_CHECK rather than assumed:

- All versions: head_dim is a multiple of 8 and at most 128; batch times heads is at most 65535.
- v1 additionally needs a power-of-two head_dim, because its block reduction is a tree over blockDim.x.
- v6 additionally needs head_dim divisible by 16 and fp16 input, because of the wmma tile shape.
- v0 refuses shapes whose score matrix would exceed 8 GiB, and v1 is slow by construction, so both belong at small S in the benchmark plan.

How each version will be checked, once there is a GPU:

- Correctness: compare against a PyTorch fp64 reference on a seeded set of shapes. Tolerance is set by measuring torch SDPA's own error on the same inputs rather than by picking a fixed epsilon.
- Timing: CUDA events, warmup, L2 flush between trials, p50 and p99.
- Build output: the nvcc flags include `-Xptxas -v`, so per-kernel register and local-memory numbers are recorded from the first build. Accumulator arrays indexed by a runtime bound can spill to local memory, which would make the ladder deltas measure local-memory bandwidth instead of the change under test. That number gets checked before any timing run.

Build: `pip install -e .` on a CUDA machine builds the `llmperf_attn` module. setup.py skips the extension where torch sees no CUDA device; `LLMPERF_FORCE_CUDA=1` builds anyway and pins `TORCH_CUDA_ARCH_LIST`.
