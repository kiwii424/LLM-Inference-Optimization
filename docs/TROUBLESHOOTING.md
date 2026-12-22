# Troubleshooting log

Problems hit during this project and how they were fixed. Newest first. Entry format: Symptom / Cause / Fix / Evidence.

## Per-trial timing dumps blow up to 440 MB

- Symptom: after the Route A timing run, results/ was 427 MB although the profile.yaml files total 1.3 MB. A single small shape produced a 6 MB raw_trials.json.
- Cause: the timing loop runs for at least 2 seconds per shape. A small shape times sub-microsecond, so 2 seconds records hundreds of thousands of samples, and each version re-times SDPA on the same shape.
- Fix: results/**/raw_trials.json is gitignored. profile.yaml keeps the percentiles and the raw_trials_sha256, which is the committed evidence; the raw dumps stay on disk for audit. A follow-up is to cap the stored sample count in the harness so the dumps stay small.
- Evidence: raw_trials totals 443 MB across 688 files against 1.26 MB of profile.yaml; the biggest raw_trials.json is a sub-microsecond SDPA shape at about 6 MB.

## nvcc is installed but not on PATH on the RunPod pytorch image

- Symptom: `nvcc --version` reports command not found on the pod, so `python setup.py build_ext` cannot compile the extension, even though torch reports CUDA 12.8 available.
- Cause: the runpod/pytorch:...-cu1281 image ships the full toolkit under /usr/local/cuda but only puts the CUDA runtime on the default PATH, not the compiler.
- Fix: export CUDA_HOME=/usr/local/cuda and prepend /usr/local/cuda/bin to PATH before building. The preflight runbook writes this to /etc/profile.d so every later shell has it.
- Evidence: /usr/local/cuda/bin/nvcc is present and reports release 12.8, V12.8.93; with it on PATH the extension builds all eight kernels and links llmperf_attn.

## yaml refuses to write torch.__version__

- Symptom: the end-to-end smoke test failed at the last step with `RepresenterError: cannot represent an object, '2.11.0'` while writing a result artifact.
- Cause: `torch.__version__` is a str subclass rather than a plain str, and `yaml.safe_dump` will not serialize subclasses. Numpy scalars in a metrics block would fail the same way.
- Fix: artifacts are normalized to plain types before writing, so any library type that leaks into an artifact is converted rather than raising.
- Evidence: the smoke test now writes and reads back a valid artifact; without the fix this would have surfaced on the pod after a full measurement rather than before it.

## The MCQA dataset moved between sessions

- Symptom: the split tests silently skipped instead of running, reporting the csv as missing.
- Cause: two problems at once. The default path was resolved against the working directory rather than the repo, and the source project had moved from `code/Python/` to `code/AI/`.
- Fix: the loader resolves candidate paths against the repo root and tries the known locations in order, so a move degrades to trying the next candidate. `LLMPERF_MCQA_CSV` still overrides everything.
- Evidence: the split tests now run against the real csv and assert 9,000 rows and a 7,200/900/900 split rather than skipping.

## torch's extension build breaks __half conversions

- Symptom: the tensor-core kernel used `float(half_value)` and `__half(float_value)`, which are the obvious spellings and compile fine in a standalone nvcc build.
- Cause: `torch.utils.cpp_extension` prepends `-D__CUDA_NO_HALF_CONVERSIONS__` to every nvcc command, which deletes the implicit `__half` conversion operator and the float constructor. Any extension using them fails to build, on every shape and every GPU.
- Fix: use `__half2float` and `__float2half` explicitly. The other six kernels are unaffected because `at::Half` carries its own conversions, which that macro does not touch.
- Evidence: `COMMON_NVCC_FLAGS` in torch 2.11.0 `utils/cpp_extension.py` contains the macro; `torch/headeronly/util/Half.h` declares `Half(float)` and `operator float()` independently of it.

## LLMPERF_FORCE_CUDA on a machine with no GPU raises IndexError

- Symptom: the documented escape hatch for building the extension without a visible device would crash inside torch instead of building.
- Cause: when `TORCH_CUDA_ARCH_LIST` is unset, torch builds its arch list by looping over visible devices, then does `arch_list[-1] += '+PTX'`. With no devices the list is empty and the index fails.
- Fix: the forced-build branch in setup.py sets `TORCH_CUDA_ARCH_LIST` before torch reads it.
- Evidence: `_get_cuda_arch_flags` in torch 2.11.0 `utils/cpp_extension.py`, the loop over `torch.cuda.device_count()` followed by the `arch_list[-1]` access.

## wc -l and pandas disagree on the MCQA dataset size

- Symptom: `wc -l` reports 9,158 data rows in dataset.csv; pandas loads 9,000.
- Cause: some question fields contain newlines inside quoted CSV strings, so line count and row count differ.
- Fix: count rows with the CSV parser, never with wc. The split is pinned at 9,000 rows, train/val/test = 7,200/900/900 with random_state=42.
- Evidence: reproduced with pandas on 2026-08-02; test set answer counts are A=300, B=232, C=212, D=156.
