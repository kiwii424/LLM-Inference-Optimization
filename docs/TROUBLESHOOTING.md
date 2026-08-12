# Troubleshooting log

Problems hit during this project and how they were fixed. Newest first. Entry format: Symptom / Cause / Fix / Evidence.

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
