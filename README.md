# LLM-Inference-Optimization

Two GPU performance projects in one repo: a CUDA attention kernel taken from a naive baseline up to a FlashAttention-style kernel, and a planned Llama-3.2-1B inference logbook that measures answer accuracy alongside every speed number.

Follow-up to [Applied-Parallel-Programming](https://github.com/kiwii424/Applied-Parallel-Programming): the same measure-first workflow, applied to attention kernels and LLM serving.

## Status

The kernels and the benchmark harness are written, and the test suite passes on CPU, but **nothing has been compiled or measured yet**. I wrote this on a Mac with no CUDA, so the first build, the first correctness run, and every number happen on a rented GPU pod. Nothing here claims a result it has not measured, which is why every Outcome below says TBD.

Done: the seven-version attention kernel ladder, the measurement library, and the tests that lock its behavior. Next: pod time.

The fastest path to review this repo is [kernels/attention](kernels/attention) for the ladder and the reasoning behind each version, then [report/interview-crib.md](report/interview-crib.md) for the questions this project is built to answer.

## What This Repo Demonstrates

- CUDA kernel work: kernel fusion, shared-memory tiling, online softmax, vectorized and asynchronous loads, warp-level reductions, tensor cores
- LLM inference behavior: prefill vs decode on the roofline, KV-cache memory accounting for GQA models, and where batching and speculative decoding stop paying off
- Measurement discipline: warmup, L2 flush between trials, p50 and p99 rather than averages, thermal flagging, and paired confidence intervals on accuracy deltas so a quantization difference is not read as real when it is noise

## Summary

| Route | Problem | What I built | Outcome |
| ----- | ------- | ------------ | ------- |
| [Route A](#route-a) | A naive attention kernel writes the S = QK^T matrix to HBM and reads it back, so runtime tracks memory traffic instead of math | Seven kernel versions, one bottleneck fixed per version. Written, not yet compiled or measured | TBD (pending GPU) |
| [Route B](#route-b) | Every serving optimization moves latency and VRAM; whether it also moves answer quality is rarely reported | Not written yet. Planned: two isolated stacks, a 900-question MCQA accuracy check at each quantization level, KV-cache predicted vs measured, and a speculative-decoding sweep | TBD (pending GPU) |

<a id="route-a"></a>

## Route A: Attention Kernel Ladder

- Problem: a naive CUDA attention kernel writes S = QK^T to HBM and reads it back, so runtime scales with memory traffic rather than compute.
- Built: seven versions, v0 naive to v6 tensor cores, each fixing one named bottleneck, plus a padding-off twin of v4 so the bank-conflict claim can be measured without profiler counters. Written on a Mac with no CUDA, so none of it has been compiled or run yet.
- Outcome: TBD (pending GPU)
- Implementation: [kernels/attention](kernels/attention)
- Validation: none yet. The correctness matrix, compute-sanitizer logs, and timing artifacts will land under [results](results).

<a id="route-b"></a>

## Route B: Llama-3.2-1B Inference Logbook

- Problem: quantization and batching are usually chosen on throughput alone, so I want the accuracy cost of each setting measured on the same 900 questions instead of assumed.
- Built: a harness with two isolated stacks (transformers with bitsandbytes for the quantization ladder, vLLM for serving performance), a 900-question pathology MCQA check at every quantization level, KV-cache predicted vs measured, and a speculative-decoding sweep across batch sizes and prompt types. Written and tested on CPU; no model has been run yet.
- Outcome: TBD (pending GPU)
- Implementation: [src/llmperf](src/llmperf), [inference](inference)
- Validation: none yet

## Traceability

Every number in this README and in [report/REPORT.md](report/REPORT.md) carries a source tag naming the artifact it came from:

```
p50 was 1.83 ms <!-- src: results/<gpu>/route_a/<run>/profile.yaml#metrics.p50_ms -->
```

`scripts/check_traceability.py` resolves each tag during the test run and fails on any number that disagrees with its artifact or has none. There are no tagged numbers yet, so it currently passes by having nothing to check. The rule comes from a gap in my last CUDA repo, where the headline runtime was real but the profiler output behind it had been gitignored.

## Structure

- [kernels/attention](kernels/attention): Route A CUDA sources and bindings
- [src/llmperf](src/llmperf): measurement library (reference math, tolerance policy, timing, artifacts, MCQA eval, benchmark runners)
- [inference](inference): one CLI per experiment, each with a `--dry-run` plan
- [scripts](scripts): one-command reproduction, plus the traceability and style gates
- [tests](tests): the CPU test suite, including an end-to-end smoke run of the Route B pipeline
- [results](results): benchmark artifacts, keyed by GPU model (empty until the first pod session)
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

- Development: macOS with no CUDA, so the kernels compile for the first time on the pod
- Measurement: RunPod single-GPU pods. Each session writes a pip freeze into [env/lockfiles](env/lockfiles), and each artifact records GPU, driver, clocks, and library versions.

## Acknowledgements

- Parts of this repo were built with help from an AI coding agent.

## License

TBD

## Contributing

This repository is a personal portfolio project, so external contributions are not expected.
