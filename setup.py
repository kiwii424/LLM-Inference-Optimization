import os
from glob import glob

from setuptools import setup


def cuda_extension():
    # Build the extension only where a CUDA toolchain exists (the pod).
    # Everywhere else this degrades to a pure-python install.
    if os.environ.get("LLMPERF_SKIP_CUDA") == "1":
        return {}
    try:
        import torch
        from torch.utils.cpp_extension import BuildExtension, CUDAExtension
    except ImportError:
        return {}
    if not (torch.cuda.is_available() or os.environ.get("LLMPERF_FORCE_CUDA") == "1"):
        return {}

    sources = sorted(glob("kernels/attention/v*.cu")) + ["kernels/attention/bindings.cpp"]
    ext = CUDAExtension(
        name="llmperf_attn",
        sources=sources,
        include_dirs=[os.path.abspath("kernels/attention/include")],
        extra_compile_args={
            "cxx": ["-O3"],
            # -lineinfo: keep source lines visible in nsys/ncu.
            # No fast-math: correctness runs need exact exp/div.
            "nvcc": ["-O3", "-lineinfo", "--expt-relaxed-constexpr"],
        },
    )
    return {"ext_modules": [ext], "cmdclass": {"build_ext": BuildExtension}}


setup(**cuda_extension())
