# Attention kernel ladder

Scaled dot-product attention, out = softmax(Q K^T / sqrt(D) + mask) V, for [B, H, S, D] tensors in fp16 or bf16 with fp32 accumulation. Seven versions; each removes one named bottleneck, so the version-to-version deltas show where the time went.

Every version passed the correctness matrix against an fp64 reference with zero failures, and the build reported zero register spills ([ptxas-sm89.txt](ptxas-sm89.txt)), so the deltas measure the change under test rather than local-memory traffic.

| Version | Change | Bottleneck it removes | Outcome, RTX 4090 |
| ------- | ------ | --------------------- | ------- |
| [v0](v0_naive.cu) | Three kernels, score matrix in HBM (fp32) | baseline | 1.00x |
| [v1](v1_fused_coalesced.cu) | One fused kernel, coalesced loads, two-pass softmax | O(S^2) HBM round trip for the score matrix | slower than v0 within its range (seq at most 512) |
| [v2](v2_smem_tiled.cu) | K/V tiles in shared memory, reused by 16 query rows | redundant global reads of K/V per query row | 1.17x |
| [v3](v3_online_softmax.cu) | Online softmax, single pass, causal tile skip | second key pass; K/V now stream from HBM once | 1.78x |
| [v4](v4_vectorized.cu) | 16-byte vector loads, unrolling, smem row padding | shared-memory bank conflicts, load instruction count | 2.10x |
| [v5](v5_warp_async.cu) | Warp-per-row with shuffle reductions, cp.async double buffering (sm80+) | reduction round trips through smem, no load/compute overlap | 2.65x |
| [v6](v6_wmma.cu) | Tensor-core score GEMM (fp16 only) | scalar FMA throughput on the QK^T GEMM | 14.6x slower than v0 at s128, 2.2x faster at s8192 |

Outcomes are geomean speedups over v0 across the shape matrix unless a shape is named; numbers from [report/REPORT.md](../../report/REPORT.md).

Notes.

- attn_v4_nopad is v4 with padding disabled. The v4 vs v4_nopad delta is the measured cost of bank conflicts, without profiler counters.
- Before sm80 the copy helper is synchronous, so v5 only tests the warp-shuffle change.
- v6 keeps the softmax and PV on the scalar path: rescaling a live wmma accumulator fragment row by row depends on the fragment layout, which is not portable. Its high shared-memory and register use gives low occupancy, and a fixed setup cost dominates at small shapes.
- The version files repeat their tile helpers on purpose: each file reads on its own, and diffing neighbors shows exactly what one rung changed.

Shape limits, all enforced with TORCH_CHECK:

- All versions: head_dim is a multiple of 8 and at most 128; batch times heads is at most 65535.
- v1 additionally needs a power-of-two head_dim, because its block reduction is a tree over blockDim.x.
- v6 additionally needs head_dim divisible by 16 and fp16 input, because of the wmma tile shape.
- v0 refuses shapes whose score matrix would exceed 8 GiB, and v1 is slow by construction, so both run only at small S in the benchmark plan.

Checks: correctness against a PyTorch fp64 reference on a seeded set of shapes, with a tolerance of twice torch SDPA's own error on the same inputs. Timing uses CUDA events, warmup, an L2 flush between trials, and p50 and p99.

Build: `pip install -e .` on a CUDA machine builds the `llmperf_attn` module. setup.py skips the extension where torch sees no CUDA device; `LLMPERF_FORCE_CUDA=1` builds anyway and pins `TORCH_CUDA_ARCH_LIST`.
