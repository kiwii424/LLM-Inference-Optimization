# LLM-Inference-Optimization

Two GPU performance projects in one repo: a CUDA attention kernel written from
scratch and optimized step by step toward FlashAttention, and a benchmark
logbook for Llama-3.2-1B inference covering quantization, batching, and
speculative decoding, with answer accuracy measured at every step.

Follow-up to [Applied-Parallel-Programming](https://github.com/kiwii424/Applied-Parallel-Programming):
the same measure-first workflow, applied to attention kernels and LLM serving.

The fastest path to review this repo is:

1. [Report](report/REPORT.md)
2. [Route A: attention kernel ladder](#route-a)
3. [Route B: Llama-3.2-1B inference logbook](#route-b)

## What This Repo Demonstrates

- LLM inference behavior: prefill vs decode on the roofline, KV-cache memory
  accounting for GQA models, and where batching and speculative decoding stop
  paying off
- CUDA kernel work: kernel fusion, shared-memory tiling, online softmax,
  vectorized and asynchronous loads, warp-level reductions, tensor cores
- Measurement practice: warmup, L2 flush between trials, p50/p99, thermal
  flags, paired bootstrap CIs for accuracy deltas, and a checker that ties
  every number in this README to a committed artifact under `results/`

## Summary

| Route | Problem | What I built | Outcome |
| ----- | ------- | ------------ | ------- |
| [Route A](#route-a) | A naive attention kernel spends its time moving the score matrix through HBM, not on math | Seven kernel versions, one bottleneck fixed per version, checked against a PyTorch fp64 reference and timed against torch SDPA and FlashAttention-2 | TBD (pending GPU) |
| [Route B](#route-b) | Quantization, batching, and speculative decoding change latency, VRAM, and answer quality at the same time | A benchmark harness with two isolated stacks, a 900-question pathology MCQA check at every quantization level, KV-cache accounting, and speculative decoding swept until it stops helping | TBD (pending GPU) |

<a id="route-a"></a>

## Route A: Attention Kernel Ladder

- Problem: a naive CUDA attention kernel writes S = QK^T to HBM and reads it
  back, so runtime scales with memory traffic rather than compute.
- Built: TBD at C1. Seven versions, v0 naive to v6 tensor cores, each fixing
  one named bottleneck. Correctness is checked against a PyTorch fp64
  reference, with the tolerance tied to the error torch SDPA itself shows on
  the same inputs.
- Outcome: TBD (pending GPU)
- Implementation: [kernels/attention](kernels/attention)
- Validation: TBD (pending GPU); correctness matrix, sanitizer logs, and
  timing artifacts under [results](results)

<a id="route-b"></a>

## Route B: Llama-3.2-1B Inference Logbook

- Problem: serving optimizations are usually chosen on throughput numbers
  alone, while their accuracy cost goes unmeasured.
- Built: TBD at C2. A harness with two isolated stacks
  (transformers+bitsandbytes for the quantization ladder, vLLM for serving
  performance), a 900-question pathology MCQA check at every quantization
  level, KV-cache predicted vs measured, and speculative decoding swept
  across batch sizes and prompt types.
- Outcome: TBD (pending GPU)
- Implementation: [src/llmperf](src/llmperf), [inference](inference)
- Validation: TBD (pending GPU); result artifacts under [results](results)

## Traceability

Every number in this README and in [report/REPORT.md](report/REPORT.md)
carries a source tag pointing at a file under [results/](results).
`scripts/check_traceability.py` resolves each tag during the test run and
fails on any number that has no committed artifact behind it.

## Structure

- [kernels/attention](kernels/attention): Route A CUDA sources and bindings
- [src/llmperf](src/llmperf): shared library (reference math, timing, MCQA
  eval, benchmark runners, artifact schema)
- [inference](inference): one CLI per Route B experiment
- [results](results): committed benchmark artifacts, keyed by GPU model
- [report](report): report, figures, site generator
- [env](env): pod setup, requirements, lockfiles
- [docs](docs): results page (GitHub Pages) and engineering logs

## How to Run

TBD at C2: `scripts/run_all.sh --dry-run` prints the full experiment plan;
on a CUDA machine, `scripts/run_all.sh` reproduces every artifact.

## Environment

- Development: macOS without CUDA; the full test suite runs on CPU
- Measurement: RunPod single-GPU pods; per-session lockfiles live in
  [env/lockfiles](env/lockfiles), and every artifact records GPU, driver,
  clocks, and library versions

## Acknowledgements

- Parts of this repo were built with help from an AI coding agent.

## License

TBD

## Contributing

This repository is a personal portfolio project, so external contributions
are not expected.
