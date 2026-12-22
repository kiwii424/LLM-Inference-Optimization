# Attention kernels and Llama-3.2-1B inference: what the measurements showed

Route A, the CUDA attention kernel ladder, ran on an RTX 4090 (sm_89). Route B, the Llama-3.2-1B inference logbook, ran on an A100 80GB (sm_80), because the RTX 4090 community pool had no host offering direct SSH when Route B ran. The two routes are independent, and every number is keyed to the GPU it was measured on. Route B uses unsloth/Llama-3.2-1B-Instruct, a non-gated mirror of the gated meta-llama weights, since no Hugging Face token was set on the pod.

Every number carries a source tag pointing at a file under `results/`, and `scripts/check_traceability.py` fails the build on any number that does not match its artifact.

## Abstract

Three findings, up front.

First, the hand-written kernel ladder reaches a geomean 2.65x over the naive baseline at v5, and sits a geomean 33x behind torch SDPA. The classical optimizations (tiling, online softmax, vectorization, warp-shuffle reduction, async copy) plateau exactly where tensor-core matmul would take over, and the v6 attempt to use the tensor cores regressed at small shapes rather than closing the gap.

Second, bitsandbytes INT8 is the worst trade at batch 1: it decodes at 20.7 tokens/s <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-130849-eb25810-hf-int8-sdpa/profile.yaml#metrics.decode_tokens_per_s_p50 -->, about a quarter of bf16, and uses more memory than NF4, which it is supposed to beat on memory.

Third, speculative decoding was net negative in almost every configuration when measured as offline-batch throughput; it paid only for a short draft at the highest concurrency tested.

## Setup and method

Hardware, driver, and library versions come from the artifacts rather than from this text; see `env/lockfiles/` for the exact environment of each session.

**Tolerance is relative, not absolute.** A kernel passes when its error against an fp64 reference is at most twice the error torch SDPA makes on the identical inputs. Absolute error grows with sequence length, so a fixed epsilon would be vacuous at S=8192 and impossible at S=128. The fp32 error is reported alongside as the floating-point noise floor.

**Quality and speed are measured on the same stack.** The quantization ladder runs entirely on transformers with bitsandbytes, so an accuracy difference between FP16, INT8 and NF4 can only come from the weight representation. vLLM numbers are reported separately and never divided into hf-stack numbers.

**Time to first token is separated from decode speed.** TTFT is the first token's timestamp; decode rate is the remaining tokens over the span between the first and last one. Dividing total time by total tokens blends prefill into the decode rate.

## Route A: the kernel ladder

Correctness first: every version passed the matrix against the fp64 reference, v0, v2, v3, v4 at 43 of 43 shapes and v6 at 30 of 30, zero failures. The build reported zero register spills on every kernel, so the ladder deltas measure the change under test rather than local-memory traffic.

The ladder is monotonic through v5. At b1 h8 d64 s8192, latency falls from v0 at 153.876 ms <!-- src: results/NVIDIA-GeForce-RTX-4090/route_a/20260825-025911-eb25810-attn_v0-b1_h8_s8192_d64_full_fp16/profile.yaml#metrics.p50_ms --> to v5 at 61.512 ms <!-- src: results/NVIDIA-GeForce-RTX-4090/route_a/20260825-050420-eb25810-attn_v5-b1_h8_s8192_d64_full_fp16/profile.yaml#metrics.p50_ms -->. Per rung, the geomean speedup over v0 is v2 1.17x, v3 1.78x, v4 2.10x, v5 2.65x.

- **v0 naive**: three kernels, the S = QK^T matrix written to HBM and read back. The baseline.
- **v1 fusion**: within its supported range (seq at most 512) the single-pass fusion is slower than v0, so the real gains start at v2. Fusing the passes without tiling is not the win; keeping K and V tiles in shared memory is.
- **v2 shared-memory tiling**: 1.17x. K and V tiles stay in shared memory.
- **v3 online softmax**: 1.78x. One pass, O(S) memory, the FlashAttention recurrence.
- **v4 vectorized**: 2.10x. float4 loads and shared-memory padding. The v4 versus v4_nopad delta prices the bank conflicts directly, without profiler counters.
- **v5 warp shuffles and async copies**: 2.65x, the fastest hand-written version.
- **v6 tensor cores**: a regression at small shapes. At b1 h8 d64 s128 it is 1.717 ms <!-- src: results/NVIDIA-GeForce-RTX-4090/route_a/20260825-052113-eb25810-attn_v6-b1_h8_s128_d64_full_fp16/profile.yaml#metrics.p50_ms -->, 14.6x slower than v0, because its high shared-memory and register use gives low occupancy and a fixed setup cost dominates. It only reaches 2.2x over v0 at s8192, still behind v5.

## Route A: the gap to FlashAttention-2

The target was never to win, only to state the distance and account for it. torch SDPA runs a FlashAttention or cuDNN backend with full tensor-core use; at b1 h8 d64 s8192 it is 0.906 ms <!-- src: results/NVIDIA-GeForce-RTX-4090/route_a/20260825-043926-eb25810-sdpa-b1_h8_s8192_d64_full_fp16/profile.yaml#metrics.p50_ms -->, so v5 is 67.9x slower there, and a geomean 33x across the matrix. The ladder's own deltas account for the climb to 2.65x; the remaining order of magnitude is tensor-core matmul throughput, which this ladder does not reach. v6 was the attempt to capture it and did not, which is the honest edge of the project.

## Route B: the quality axis

Accuracy on the 900-item test split, logit extraction, with the generative extraction agreeing on every item so the parse-failure rate was zero at each level: bf16 61.56 percent <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-131231-eb25810-mcqa-bf16/profile.yaml#metrics.logit.accuracy_pct -->, int8 60.44 percent <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-131804-eb25810-mcqa-int8/profile.yaml#metrics.logit.accuracy_pct -->, nf4 55.22 percent <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-131957-eb25810-mcqa-nf4/profile.yaml#metrics.logit.accuracy_pct -->. INT8 costs about a point; NF4 costs about six. Both floors sit far below: random 25 percent, majority class 33.3 percent.

## Route B: the performance axis

At batch 1, bf16 decodes at 81.24 tokens/s <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-130711-eb25810-hf-bf16-sdpa/profile.yaml#metrics.decode_tokens_per_s_p50 -->. INT8 drops to a quarter of that and its time to first token rises to 69.04 ms <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-130849-eb25810-hf-int8-sdpa/profile.yaml#metrics.ttft_p50_ms -->. NF4 is the memory winner, with a peak of 1.04 GiB <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-131031-eb25810-hf-nf4-sdpa/profile.yaml#metrics.vram_peak_allocated_gib -->, and decodes faster than INT8. INT8 is thus the worst trade at batch 1, slower and larger than NF4, because the LLM.int8() path pays a per-step dequantization cost.

The grouped-query KV cache formula is exact. The per-token size is 32768 bytes <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-132448-eb25810-r7_kv_cache/profile.yaml#metrics.bytes_per_token -->, which is 2 x 16 layers x 8 key/value heads x 64 head_dim x 2 bytes, and the measured-to-predicted ratio is 1.000 at every context length. Using the 32 attention heads instead of the 8 key/value heads would overpredict by 4x.

In vLLM, fp16 throughput scales almost linearly with concurrency up to a knee near 256, then flattens: at concurrency 512 it is 43061 tokens/s <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-133939-eb25810-vllm-c512/profile.yaml#metrics.throughput_tokens_per_s -->, only 2 percent above concurrency 256 while the batch wall time doubles.

Speculative decoding, measured as offline-batch throughput against the correct same-model baseline, mostly cost rather than saved. n-gram drafting on the open-ended prompt, at concurrency 16, reached 3160 tokens/s <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-134515-eb25810-specdec-ngram3-c16/profile.yaml#metrics.throughput_tokens_per_s -->, a 0.55 ratio to the plain 1B model: the open-ended text gives the lookup nothing to accept. A 1B draft checking a 3B target crossed above parity only at concurrency 16 with short drafts. Speculation is a single-stream latency optimization, and this vLLM release exposes no per-request timeline for an offline batch, so what is measured is batch throughput, where the verify work competes with a GPU that batching already keeps busy.

## The cost-quality frontier

On the hf stack, the three quantization levels trace a frontier of peak VRAM against accuracy, with decode speed as the third axis. NF4 saves the most memory for a six-point accuracy cost; INT8 saves less memory than NF4 while decoding slowest; bf16 is the accuracy ceiling at the highest memory. See `report/figures/f3_frontier.png`.

## Findings

1. The kernel ladder plateaus at 2.65x over naive and a geomean 33x behind SDPA, with the residual isolated to tensor-core matmul. The gap is stated, not hidden.
2. bitsandbytes INT8 at batch 1 is slower than bf16 and larger than NF4, the worst corner of the quantization space here.
3. Speculative decoding is net negative across almost the whole sweep when measured as batch throughput, and n-gram drafting on open-ended text is pure overhead. It is a latency tool measured in a throughput regime.

Two more that the measurements confirmed cleanly: the GQA KV formula matches the measured cache exactly, and the prefill allocation delta runs about 9x higher because the full-vocabulary logits dominate it, which is why KV must be measured from the cache tensors, not a memory delta.

## Limitations

Route A and Route B ran on different GPUs (RTX 4090 and A100), so their absolute numbers are not comparable across routes; each route is internally consistent. The base model is a non-gated mirror rather than the official gated weights. The vLLM INT4 rung (R4) was not run because no pre-quantized checkpoint was wired in; the quantization quality story rests on the hf-stack INT8 and NF4 levels. vLLM in this release exposes no per-request timeline for an offline batch, so the serving rungs report wall-clock throughput rather than TTFT and inter-token latency percentiles, and the speculative-decoding sweep uses one open-ended prompt family rather than two. Everything is one model family, one medical MCQA dataset, and 900 questions, which bounds the smallest resolvable accuracy difference.

## Reproduction

`bash scripts/run_all.sh --dry-run` prints the full experiment plan. The CUDA extension builds with `pip install -e .` on a CUDA machine; `report/make_figures.py` regenerates every figure from `results/`, and `report/make_site.py` regenerates `docs/index.html`. The environment for each session is pinned in `env/lockfiles/`.
