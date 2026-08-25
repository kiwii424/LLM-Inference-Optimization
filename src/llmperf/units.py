"""Unit conversions used across the measurement code.

These appear in enough places that spelling them out each time invites a
factor-of-1000 mistake between GB and GiB, which is exactly the kind of error
a memory number should never carry.
"""

BYTES_PER_GIB = 1024 ** 3
BYTES_PER_GB = 1e9
FLOPS_PER_TFLOP = 1e12
PERCENT = 100.0


def to_gib(num_bytes: float) -> float:
    return num_bytes / BYTES_PER_GIB


def to_gb(num_bytes: float) -> float:
    return num_bytes / BYTES_PER_GB


def rate_tflops(flops: float, seconds: float) -> float:
    return flops / seconds / FLOPS_PER_TFLOP


def rate_gbytes_per_s(num_bytes: float, seconds: float) -> float:
    return num_bytes / seconds / BYTES_PER_GB
