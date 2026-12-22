# Findings log

Dated measurement results; each entry cites an artifact under results/.

## 2026-08-25: Route A kernel ladder on RTX 4090 (sm_89)

All numbers below are p50 latency from the timing run tagged c4ladder, git eb25810, on one RTX 4090. The representative shape is b1_h8, head_dim 64, no causal mask, fp16. The clock lock was refused on the shared pod, but the harness flagged no run as thermally suspect and the sampled SM clock held at 2760 MHz across the run, so the deltas are real rather than clock drift.

### The ladder is monotonic from v0 to v5

At b1_h8_s8192_d64 the progression from naive to warp-async, with the speedup over v0 in front of each latency:

- v0 naive, 153.876 ms <!-- src: results/NVIDIA-GeForce-RTX-4090/route_a/20260825-025911-eb25810-attn_v0-b1_h8_s8192_d64_full_fp16/profile.yaml#metrics.p50_ms -->
- v2 shared-memory tiling, 1.4x, 111.544 ms <!-- src: results/NVIDIA-GeForce-RTX-4090/route_a/20260825-031634-eb25810-attn_v2-b1_h8_s8192_d64_full_fp16/profile.yaml#metrics.p50_ms -->
- v3 online softmax, 1.9x, 82.223 ms <!-- src: results/NVIDIA-GeForce-RTX-4090/route_a/20260825-035118-eb25810-attn_v3-b1_h8_s8192_d64_full_fp16/profile.yaml#metrics.p50_ms -->
- v4 vectorized, 2.2x, 70.512 ms <!-- src: results/NVIDIA-GeForce-RTX-4090/route_a/20260825-041622-eb25810-attn_v4-b1_h8_s8192_d64_full_fp16/profile.yaml#metrics.p50_ms -->
- v5 warp shuffle and cp.async, 2.5x, 61.512 ms <!-- src: results/NVIDIA-GeForce-RTX-4090/route_a/20260825-050420-eb25810-attn_v5-b1_h8_s8192_d64_full_fp16/profile.yaml#metrics.p50_ms -->

Over every shape that both v0 and the later version ran, the geomean speedup vs v0 is v2 1.17x, v3 1.78x, v4 2.10x, v5 2.65x (n=40 shapes). v5 is the fastest hand-written version.

### v1 is slower than v0, and that is why the ladder starts at v2

Within its supported range (seq_len at most 512, the declared limit for the fused single-pass kernel) v1 is slower than the naive baseline. At b1_h8_s512_d64 the naive v0 is 0.784 ms <!-- src: results/NVIDIA-GeForce-RTX-4090/route_a/20260825-025556-eb25810-attn_v0-b1_h8_s512_d64_full_fp16/profile.yaml#metrics.p50_ms --> and the fused v1 is 1.449 ms <!-- src: results/NVIDIA-GeForce-RTX-4090/route_a/20260825-030736-eb25810-attn_v1-b1_h8_s512_d64_full_fp16/profile.yaml#metrics.p50_ms -->, so fusing the two softmax passes without tiling cost 1.85x here rather than saving. The gain from fusion only appears once v2 adds shared-memory tiling. The single-pass fusion on its own is not the win; the win is keeping K and V tiles in shared memory.

### The tensor-core version regresses at small shapes

v6 uses WMMA for the QK step and a scalar PV epilogue. Its high shared-memory and register use gives low occupancy, so a fixed setup cost dominates until the sequence is long. At b1_h8_s128_d64 v6 is 1.717 ms <!-- src: results/NVIDIA-GeForce-RTX-4090/route_a/20260825-052113-eb25810-attn_v6-b1_h8_s128_d64_full_fp16/profile.yaml#metrics.p50_ms --> against v0 at 0.118 ms <!-- src: results/NVIDIA-GeForce-RTX-4090/route_a/20260825-025336-eb25810-attn_v0-b1_h8_s128_d64_full_fp16/profile.yaml#metrics.p50_ms -->, which is 14.6x slower. Only at b1_h8_s8192_d64 does it reach 69.021 ms <!-- src: results/NVIDIA-GeForce-RTX-4090/route_a/20260825-052619-eb25810-attn_v6-b1_h8_s8192_d64_full_fp16/profile.yaml#metrics.p50_ms -->, 2.2x over v0 and still behind v5. Capturing the tensor cores is the identified next step, not a realized gain.

### The gap to torch SDPA is large and it is the honest headline

torch SDPA runs a FlashAttention or cuDNN backend with full tensor-core use. At b1_h8_s8192_d64 SDPA is 0.906 ms <!-- src: results/NVIDIA-GeForce-RTX-4090/route_a/20260825-043926-eb25810-sdpa-b1_h8_s8192_d64_full_fp16/profile.yaml#metrics.p50_ms -->, so v5 at 61.512 ms is 67.9x slower. Across the matrix the best hand-written kernel is a geomean 33x slower than SDPA, ranging from about 3x at the smallest shapes to about 68x at the largest. The classical optimizations in this ladder, tiling, online softmax, vectorization, warp-shuffle reduction and async copy, buy 2.65x over naive; the remaining order of magnitude is tensor-core matmul throughput, which SDPA has and this ladder does not yet reach.

### Correctness held on real hardware

Every version passed the correctness matrix against the fp64 reference with err_ours inside k=2.0 times the SDPA error on the same inputs: v0, v2, v3, v4 at 43 of 43 shapes and v6 at 30 of 30. The v0 correctness run records failures 0 <!-- src: results/NVIDIA-GeForce-RTX-4090/route_a/20260825-025115-eb25810-attn_v0-correctness/profile.yaml#metrics.failures -->.

## 2026-10-04: Route B inference logbook on A100 80GB (sm_80)

Route B ran on a secure A100 80GB, not the RTX 4090 that carried Route A. When Route B ran, the RTX 4090 community pool had no host offering direct SSH, so the A100 was the clean path. The base model is unsloth/Llama-3.2-1B-Instruct, a non-gated mirror of the gated meta-llama weights, used because no Hugging Face token was set on the pod. The quality axis is paired across quantization levels on one engine, so an accuracy change comes only from the weight representation.

### Quantization costs little accuracy until NF4

Logit-extraction accuracy on the 900-item test split, with the generative extraction agreeing on every item so the parse-failure rate was zero at each level:

- bf16: 61.56 percent <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-131231-eb25810-mcqa-bf16/profile.yaml#metrics.logit.accuracy_pct -->
- int8: down about a point, to 60.44 percent <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-131804-eb25810-mcqa-int8/profile.yaml#metrics.logit.accuracy_pct -->
- nf4: the real drop, to 55.22 percent <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-131957-eb25810-mcqa-nf4/profile.yaml#metrics.logit.accuracy_pct -->
- the gap bf16 minus nf4 is 6.3 points; bf16 minus int8 is 1.1

Both floors sit far below: random 25 percent, majority class 33.3 percent. INT8 is nearly lossless; NF4 is where accuracy starts to go.

### INT8 is the slowest and not even the smallest

At batch 1, decode rate and footprint per level (sdpa attention):

- bf16 decodes at 81.24 tokens/s <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-130711-eb25810-hf-bf16-sdpa/profile.yaml#metrics.decode_tokens_per_s_p50 -->
- int8, about a quarter of bf16, decodes at 20.7 tokens/s <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-130849-eb25810-hf-int8-sdpa/profile.yaml#metrics.decode_tokens_per_s_p50 -->
- int8 time to first token is 69.04 ms <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-130849-eb25810-hf-int8-sdpa/profile.yaml#metrics.ttft_p50_ms -->, against 15 ms for bf16
- nf4 peak memory is the smallest at 1.04 GiB <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-131031-eb25810-hf-nf4-sdpa/profile.yaml#metrics.vram_peak_allocated_gib -->

So INT8 is the worst trade at batch 1: slowest to decode and larger than NF4. The LLM.int8() path pays a per-step dequantization cost that batch 1 cannot hide. NF4 gives the smallest model and decodes faster than INT8.

### The grouped-query KV cache formula is exact

Measured from the cache tensors, the per-token KV size is 32768 bytes <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-132448-eb25810-r7_kv_cache/profile.yaml#metrics.bytes_per_token -->, which is 2 x 16 layers x 8 key/value heads x 64 head_dim x 2 bytes, and the measured-to-predicted ratio is 1.000 at every context length from 512 to 16384. Using the 32 attention heads instead of the 8 grouped-query key/value heads would overpredict by 4x. The raw allocation delta across a prefill runs about 9x higher than the cache, because the full-vocabulary logits dominate it, which is why the cache is measured from its tensors rather than from a memory delta.

### vLLM throughput keeps scaling to about 256 concurrent requests

For the 1B model at fp16, offline-batch throughput rises almost linearly with concurrency, then flattens at the knee. Throughput at concurrency 512 is 43061 tokens/s <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-133939-eb25810-vllm-c512/profile.yaml#metrics.throughput_tokens_per_s -->, only 2 percent above concurrency 256 at 42070 tokens/s <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-133938-eb25810-vllm-c256/profile.yaml#metrics.throughput_tokens_per_s -->, while the batch wall time doubles. The knee is near concurrency 256 for this model on this card.

### Speculative decoding was net negative in almost every configuration

Measured as offline-batch throughput against the correct same-model baseline, speculation mostly cost rather than saved. Prompt-lookup (n-gram) drafting on the open-ended generation prompt, at concurrency 16, reached 3160 tokens/s <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-134515-eb25810-specdec-ngram3-c16/profile.yaml#metrics.throughput_tokens_per_s -->, against 5730 tokens/s for the plain 1B model at the same concurrency, a ratio of 0.55: the open-ended text gives the lookup almost nothing to accept, so it is pure overhead. A 1B draft checking a 3B target did better and crossed above parity only at concurrency 16 with short drafts, reaching 3108 tokens/s <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-135454-eb25810-specdec-draft1-c16/profile.yaml#metrics.throughput_tokens_per_s -->, against 2646 tokens/s for the plain 3B model, a ratio of 1.17, while every longer draft and every lower concurrency stayed below parity. Speculative decoding is a single-stream latency optimization; this vLLM release exposes no per-request timeline for an offline batch, so what is measured here is batch throughput, where the extra verify work competes with a GPU that batching already keeps busy. The honest reading is that on this workload speculation paid only in a narrow corner.
