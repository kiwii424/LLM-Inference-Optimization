# LLM-Inference-Optimization

A CUDA attention kernel written seven times, from a naive version up to a FlashAttention-style one, and a speed and accuracy logbook for Llama-3.2-1B inference.

On an RTX 4090 my fastest kernel (v5) is a geomean 2.65x faster than the naive v0 and 33x slower than PyTorch SDPA across the shape matrix. On an A100, bitsandbytes INT8 decoded Llama-3.2-1B at a quarter of bf16 speed at batch 1 and used more memory than NF4.

**Route A, attention kernels:** p50 latency against sequence length for every version and torch SDPA, b1 h8 d64, fp16, RTX 4090.

![Kernel ladder latency against sequence length](report/figures/f1_ladder.png)

| Kernel, b1 h8 d64 s8192 fp16 | p50 latency (ms) | Speedup over v0 |
| --- | --- | --- |
| v0 naive (baseline) | 153.876 <!-- src: results/NVIDIA-GeForce-RTX-4090/route_a/20260825-025911-eb25810-attn_v0-b1_h8_s8192_d64_full_fp16/profile.yaml#metrics.p50_ms --> | 1.00x |
| v5 warp shuffles + async copy | 61.512 <!-- src: results/NVIDIA-GeForce-RTX-4090/route_a/20260825-050420-eb25810-attn_v5-b1_h8_s8192_d64_full_fp16/profile.yaml#metrics.p50_ms --> | 2.50x |
| torch SDPA | 0.906 <!-- src: results/NVIDIA-GeForce-RTX-4090/route_a/20260825-043926-eb25810-sdpa-b1_h8_s8192_d64_full_fp16/profile.yaml#metrics.p50_ms --> | 169.8x |

**Route B, quantization:** Llama-3.2-1B-Instruct on transformers + bitsandbytes, batch 1, A100 80GB. Accuracy is on a 900-question pathology multiple-choice set.

| Weights | Accuracy (%) | Decode p50 (tokens/s) | Peak VRAM (GiB) |
| --- | --- | --- | --- |
| bf16 (baseline) | 61.56 <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-131231-eb25810-mcqa-bf16/profile.yaml#metrics.logit.accuracy_pct --> | 81.24 <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-130711-eb25810-hf-bf16-sdpa/profile.yaml#metrics.decode_tokens_per_s_p50 --> | 2.32 <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-130711-eb25810-hf-bf16-sdpa/profile.yaml#metrics.vram_peak_allocated_gib --> |
| int8 | 60.44 <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-131804-eb25810-mcqa-int8/profile.yaml#metrics.logit.accuracy_pct --> | 20.70 <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-130849-eb25810-hf-int8-sdpa/profile.yaml#metrics.decode_tokens_per_s_p50 --> | 1.41 <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-130849-eb25810-hf-int8-sdpa/profile.yaml#metrics.vram_peak_allocated_gib --> |
| nf4 | 55.22 <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-131957-eb25810-mcqa-nf4/profile.yaml#metrics.logit.accuracy_pct --> | 60.04 <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-131031-eb25810-hf-nf4-sdpa/profile.yaml#metrics.decode_tokens_per_s_p50 --> | 1.04 <!-- src: results/NVIDIA-A100-SXM4-80GB/route_b/20261004-131031-eb25810-hf-nf4-sdpa/profile.yaml#metrics.vram_peak_allocated_gib --> |

Every number above comes from a `profile.yaml` under [results](results); `scripts/check_traceability.py` checks each one during `pytest`. The speedup column is computed from the latencies.

```
bash scripts/run_all.sh   # on a CUDA GPU; --dry-run prints the plan
```

## What I wrote and what came from elsewhere

- Mine: the seven kernels in [kernels/attention](kernels/attention), the measurement library in [src/llmperf](src/llmperf) (fp64 reference, tolerance policy, timing, KV-cache accounting, MCQA scoring), the experiment scripts in [inference](inference), the tests, and the report and figure generators.
- From elsewhere: torch SDPA is the baseline; transformers, bitsandbytes and vLLM run Route B; the weights are the unsloth/Llama-3.2-1B-Instruct mirror. The MCQA questions come from an earlier fine-tuning project and are not included; point `LLMPERF_MCQA_CSV` at the csv. Parts of the code were written with help from an AI coding agent.

## More

- [report/REPORT.md](report/REPORT.md): the full writeup, including the KV-cache, vLLM batching and speculative-decoding results.
- [kernels/attention](kernels/attention): what each kernel version changes.
- [docs/index.html](docs/index.html): results page with all six figures.
- Follow-up to [Applied-Parallel-Programming](https://github.com/kiwii424/Applied-Parallel-Programming).
