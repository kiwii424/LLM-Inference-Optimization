# LLM-Inference-Optimization

Two GPU performance projects in one repo: a CUDA attention kernel taken from a naive baseline up to a FlashAttention-style kernel, and a planned Llama-3.2-1B inference logbook that measures answer accuracy alongside every speed number.

Follow-up to [Applied-Parallel-Programming](https://github.com/kiwii424/Applied-Parallel-Programming): the same measure-first workflow, applied to attention kernels and LLM serving.

## Status

Measured. Route A (the kernel ladder) ran on an RTX 4090; Route B (the inference logbook) on an A100 80GB, because the 4090 community pool had no direct-SSH host when Route B ran. The kernels compile with zero register spills and pass the correctness matrix against an fp64 reference. Every number below traces to an artifact under [results](results), enforced by `scripts/check_traceability.py`.

Headline: the kernel ladder reaches 2.65x over naive by v5 and sits a geomean 33x behind torch SDPA; bitsandbytes INT8 is slower than bf16 and larger than NF4 at batch 1; speculative decoding was net negative across almost the whole sweep. Full writeup in [report/REPORT.md](report/REPORT.md); results page in [docs/index.html](docs/index.html).

The fastest path to review this repo is [kernels/attention](kernels/attention) for the ladder and the reasoning behind each version, then [report/interview-crib.md](report/interview-crib.md) for the questions this project is built to answer.

## What This Repo Demonstrates

- CUDA kernel work: kernel fusion, shared-memory tiling, online softmax, vectorized and asynchronous loads, warp-level reductions, tensor cores
- LLM inference behavior: prefill vs decode on the roofline, KV-cache memory accounting for GQA models, and where batching and speculative decoding stop paying off
- Measurement discipline: warmup, L2 flush between trials, p50 and p99 rather than averages, thermal flagging, and paired confidence intervals on accuracy deltas so a quantization difference is not read as real when it is noise

## Summary

| Route | Problem | What I built | Outcome |
| ----- | ------- | ------------ | ------- |
| [Route A](#route-a) | A naive attention kernel writes the S = QK^T matrix to HBM and reads it back, so runtime tracks memory traffic instead of math | Seven kernel versions, one bottleneck fixed per version | Monotonic v0 to v5, 2.65x over naive at v5; geomean 33x behind torch SDPA, residual isolated to tensor cores (v6 regressed at small shapes) |
| [Route B](#route-b) | Every serving optimization moves latency and VRAM; whether it also moves answer quality is rarely reported | Two isolated stacks, a 900-question MCQA accuracy check at each quantization level, KV-cache predicted vs measured, and a speculative-decoding sweep | INT8 decodes at a quarter of bf16 and is larger than NF4; GQA KV formula matches measurement exactly; throughput knee near concurrency 256; speculation paid only for a short draft at high concurrency |

<a id="route-a"></a>

## Route A: Attention Kernel Ladder

- Problem: a naive CUDA attention kernel writes S = QK^T to HBM and reads it back, so runtime scales with memory traffic rather than compute.
- Built: seven versions, v0 naive to v6 tensor cores, each fixing one named bottleneck, plus a padding-off twin of v4 so the bank-conflict claim can be measured without profiler counters.
- Outcome: the ladder is monotonic through v5 (geomean 2.65x over v0); v6 tensor cores regressed at small shapes rather than closing the gap, so the best hand-written kernel trails torch SDPA by a geomean 33x, with the residual isolated to tensor-core matmul. Numbers in [report/REPORT.md](report/REPORT.md) and [docs/FINDINGS.md](docs/FINDINGS.md).
- Implementation: [kernels/attention](kernels/attention)
- Validation: correctness matrix against an fp64 reference, zero failures; ptxas summary in [kernels/attention/ptxas-sm89.txt](kernels/attention/ptxas-sm89.txt); timing artifacts under [results](results).

<a id="route-b"></a>

## Route B: Llama-3.2-1B Inference Logbook

- Problem: quantization and batching are usually chosen on throughput alone, so I want the accuracy cost of each setting measured on the same 900 questions instead of assumed.
- Built: a harness with two isolated stacks (transformers with bitsandbytes for the quantization ladder, vLLM for serving performance), a 900-question pathology MCQA check at every quantization level, KV-cache predicted vs measured, and a speculative-decoding sweep across draft lengths and concurrencies.
- Outcome: quantization costs little accuracy until NF4 (bf16 61.56%, int8 60.44%, nf4 55.22%); INT8 is the worst trade at batch 1 (slowest decode, larger than NF4); the GQA KV formula matches the measured cache exactly; throughput saturates near concurrency 256; speculative decoding was net negative in almost every configuration. Numbers in [report/REPORT.md](report/REPORT.md) and [docs/FINDINGS.md](docs/FINDINGS.md).
- Implementation: [src/llmperf](src/llmperf), [inference](inference)
- Validation: 900-item test split with paired floors; artifacts under [results](results). Base model unsloth/Llama-3.2-1B-Instruct (non-gated mirror; no HF token was set on the pod)

## Traceability

Every number in this README and in [report/REPORT.md](report/REPORT.md) carries a source tag naming the artifact it came from:

```
p50 was 1.83 ms <!-- src: results/<gpu>/route_a/<run>/profile.yaml#metrics.p50_ms -->
```

`scripts/check_traceability.py` resolves each tag during the test run and fails on any number that disagrees with its artifact or has none. The rule comes from a gap in my last CUDA repo, where the headline runtime was real but the profiler output behind it had been gitignored.

## Structure

- [kernels/attention](kernels/attention): Route A CUDA sources and bindings
- [src/llmperf](src/llmperf): measurement library (reference math, tolerance policy, timing, artifacts, MCQA eval, benchmark runners)
- [inference](inference): one CLI per experiment, each with a `--dry-run` plan
- [scripts](scripts): one-command reproduction, plus the traceability and style gates
- [tests](tests): the CPU test suite, including an end-to-end smoke run of the Route B pipeline
- [results](results): benchmark artifacts, keyed by GPU model
- [report](report): report, interview answers, figure and site generators
- [docs](docs): results page and engineering logs
- [env](env): pod setup and pinned requirements

## How to Run

```
pytest                              # the full CPU suite
bash scripts/run_all.sh --dry-run   # print the experiment plan, run nothing
bash scripts/run_all.sh             # on a CUDA machine, reproduce every artifact
```

The MCQA dataset is not vendored here; it belongs to the fine-tuning project that first used it. Point `LLMPERF_MCQA_CSV` at the csv, or leave it unset and the loader will look in the usual place.

## Environment

- Development: macOS with no CUDA; the kernels first compiled on the pod (RTX 4090 for Route A, A100 for Route B)
- Measurement: RunPod single-GPU pods. Each session writes a pip freeze into [env/lockfiles](env/lockfiles), and each artifact records GPU, driver, clocks, and library versions.

## Acknowledgements

- Parts of this repo were built with help from an AI coding agent.

## License

TBD

## Contributing

This repository is a personal portfolio project, so external contributions are not expected.
