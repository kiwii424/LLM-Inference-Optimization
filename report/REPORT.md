# Attention kernels and Llama-3.2-1B inference: what the measurements showed

Status: no measurements yet. The kernels and the harness are written and the test suite passes on CPU, but the first compile and every number below wait for a GPU pod. Sections are laid out so that filling them in is the only remaining work; nothing here states a result that does not exist.

Every number in the final version carries a source tag pointing at a file under `results/`, and `scripts/check_traceability.py` fails the build on any number that does not match its artifact.

## Abstract

Three findings, stated up front, once there are three. TBD.

## Setup and method

Hardware, driver, and library versions come from the artifacts rather than from this text; see `env/lockfiles/` for the exact environment of each session.

Three method choices shape everything below.

**Tolerance is relative, not absolute.** A kernel passes when its error against an fp64 reference is at most twice the error torch SDPA makes on the identical inputs. Absolute error grows with sequence length, so a fixed epsilon would be vacuous at S=8192 and impossible at S=128. The fp32 error is reported alongside as the floating-point noise floor.

**Quality and speed are measured on the same stack.** The quantization ladder runs entirely on transformers with bitsandbytes, so an accuracy difference between FP16, INT8 and NF4 can only come from the weight representation. vLLM numbers are reported separately and never divided into hf-stack numbers. vLLM quality is re-measured on vLLM so each frontier is internally consistent.

**Time to first token is separated from decode speed.** TTFT is the timestamp of the first streamed token; decode rate is the remaining tokens over the span between the first and last one. Dividing total time by total tokens blends prefill into the decode rate, which makes a long prompt look like slow generation.

## Route A: the kernel ladder

One subsection per version, each as bottleneck, change, evidence, result.

### v0 naive: the score matrix in HBM

TBD.

### v1 fusion and coalescing

TBD.

### v2 shared-memory tiling

TBD.

### v3 online softmax

TBD.

### v4 vectorized loads and bank conflicts

The v4 versus v4_nopad delta measures the cost of shared-memory bank conflicts directly, so this claim does not depend on profiler counters being available in the container. TBD.

### v5 warp shuffles and asynchronous copies

TBD.

### v6 tensor cores

TBD.

## Route A: what explains the gap to FlashAttention-2

The target is not to win. It is to state the remaining distance and account for it. The accounting uses this project's own version-to-version deltas rather than speculation about another implementation: the v6 minus v5 delta prices tensor cores, v4 minus v4_nopad prices bank conflicts, and so on. Named candidates for the residual, to be ranked once measured: tensor-core utilization, tile size and occupancy, load and compute overlap, scheduling, epilogue cost. TBD.

## Route B: the performance axis

TBD.

## Route B: the quality axis

Accuracy is reported next to two floors: 25 percent for random guessing and 33.3 percent for always answering A, which is the majority class in this split. A model that collapses to one letter scores 33.3 percent, so accuracy alone would not reveal the collapse.

Quantization deltas are paired: every level answers the same 900 questions, so the comparison uses a paired bootstrap over per-item differences plus McNemar's test. At this sample size an unpaired interval is roughly three points wide, which is larger than most quantization effects. A delta inside its own interval is reported as unresolved rather than as a result. TBD.

## The cost-quality frontier

VRAM against accuracy, one line per stack, point size showing throughput. The question it answers: how much accuracy does a gigabyte of saved memory cost. TBD.

## Findings

TBD. Candidates that are pre-registered as expected, so that confirming them is not presented as a discovery: INT8 running slower than FP16 at batch 1, answer formatting degrading before accuracy does, attention implementation barely mattering at batch-1 decode, speculative decoding turning negative at high concurrency, and measured KV memory exceeding the analytic prediction.

## Limitations

TBD. Known in advance: a single GPU model, a single model family, one evaluation dataset in one medical domain, and 900 questions, which bounds the smallest resolvable accuracy difference.

## Reproduction

`bash scripts/run_all.sh --dry-run` prints the full experiment plan. On a CUDA machine, `bash scripts/run_all.sh` reproduces every artifact under `results/`. The environment for each session is pinned in `env/lockfiles/`.
