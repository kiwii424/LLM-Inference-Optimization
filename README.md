# LLM-Inference-Optimization

Two GPU performance projects in one repo: a CUDA attention kernel taken from a naive baseline up to a FlashAttention-style kernel, and a planned Llama-3.2-1B inference logbook that measures answer accuracy alongside every speed number.

Follow-up to [Applied-Parallel-Programming](https://github.com/kiwii424/Applied-Parallel-Programming): the same measure-first workflow, applied to attention kernels and LLM serving.

## Status

The kernels are written and reviewed but **not compiled yet**. I wrote them on a Mac with no CUDA, so the first build, the first correctness run, and every measurement happen on a rented GPU pod. Nothing in this repo claims a number it has not measured, which is why every Outcome below still says TBD.

Done: the seven-version attention kernel ladder. Next: the benchmark harness, then pod time.

The fastest path to review this repo is [kernels/attention](kernels/attention), which holds the ladder and the reasoning behind each version.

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
- Built: nothing yet. Planned: a harness with two isolated stacks (transformers with bitsandbytes for the quantization ladder, vLLM for serving performance), a 900-question pathology MCQA check at every quantization level, KV-cache predicted vs measured, and a speculative-decoding sweep across batch sizes and prompt types.
- Outcome: TBD (pending GPU)
- Implementation: not written yet
- Validation: none yet

## Traceability

Once measurements exist, every number in this README and in the report will carry a source tag pointing at a file under [results/](results), and a checker will fail the test run on any number with no artifact behind it. Neither the checker nor the results exist yet. The rule comes from a gap in my last CUDA repo, where the headline runtime was real but the profiler output behind it had been gitignored.

## Structure

- [kernels/attention](kernels/attention): Route A CUDA sources and bindings
- [results](results): benchmark artifacts, keyed by GPU model (empty until the first pod session)
- [docs](docs): results page and engineering logs
- [env](env): pod setup and pinned requirements
- `src/llmperf`, `inference`, `report`, `scripts`, `tests`: the benchmark harness, CLIs, report, and test suite. Not written yet.

## How to Run

Not written yet. The plan is one entry point: `scripts/run_all.sh --dry-run` prints the experiment plan, and `scripts/run_all.sh` on a CUDA machine reproduces every artifact.

## Environment

- Development: macOS with no CUDA, so the kernels compile for the first time on the pod
- Measurement: RunPod single-GPU pods. Each session writes a pip freeze into [env/lockfiles](env/lockfiles), and each artifact records GPU, driver, clocks, and library versions.

## Acknowledgements

- Parts of this repo were built with help from an AI coding agent.

## License

TBD

## Contributing

This repository is a personal portfolio project, so external contributions are not expected.
