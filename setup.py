import os
from glob import glob

from setuptools import setup


def cuda_extension():
    # Build the extension only where torch sees a CUDA device (the pod).
    # LLMPERF_FORCE_CUDA=1 builds without one; LLMPERF_SKIP_CUDA=1 skips.
    # Everywhere else this degrades to a pure-python install.
    if os.environ.get("LLMPERF_SKIP_CUDA") == "1":
        return {}
    try:
        import torch
        from torch.utils.cpp_extension import BuildExtension, CUDAExtension
    except ImportError:
        return {}
    forced = os.environ.get("LLMPERF_FORCE_CUDA") == "1"
    if not (torch.cuda.is_available() or forced):
        return {}
    if forced and not torch.cuda.is_available():
        # torch derives arch flags from visible devices and raises IndexError
        # when there are none, so a forced build has to name the targets
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0;8.6;8.9")

    sources = sorted(glob("kernels/attention/v*.cu")) + ["kernels/attention/bindings.cpp"]
    ext = CUDAExtension(
        name="llmperf_attn",
        sources=sources,
        include_dirs=[os.path.abspath("kernels/attention/include")],
        extra_compile_args={
            "cxx": ["-O3"],
            # -lineinfo: keep source lines visible in nsys/ncu.
            # -Xptxas -v: print per-kernel register and local-memory usage, so
            # accumulator spills show up at build time instead of in timings.
            # No fast-math: correctness runs need exact exp/div.
            "nvcc": ["-O3", "-lineinfo", "-Xptxas", "-v"],
        },
    )
    return {"ext_modules": [ext], "cmdclass": {"build_ext": BuildExtension}}


setup(**cuda_extension())
