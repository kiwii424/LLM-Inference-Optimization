"""Roofline placement.

Answers the question the report has to answer: why decode is memory-bound.
A batch-1 decode step reads every weight to produce one token, so its
arithmetic intensity is around 1 flop per byte while the hardware needs
hundreds before compute becomes the limit. Peak numbers are measured on the
pod, never taken from a spec sheet.
"""

from dataclasses import dataclass

from .units import BYTES_PER_GB, FLOPS_PER_TFLOP, rate_gbytes_per_s, rate_tflops

FLOPS_PER_PARAMETER = 2  # one multiply and one add per weight


@dataclass
class DevicePeaks:
    """Measured device ceilings. Fill from a microbenchmark, not from memory."""
    hbm_gbytes_per_s: float
    fp16_tensor_tflops: float
    fp32_tflops: float = 0.0
    source: str = "unverified"

    @property
    def bandwidth_bytes_per_s(self) -> float:
        return self.hbm_gbytes_per_s * BYTES_PER_GB

    @property
    def compute_flops_per_s(self) -> float:
        return self.fp16_tensor_tflops * FLOPS_PER_TFLOP

    @property
    def ridge_point(self) -> float:
        """Flops per byte where the compute roof meets the bandwidth roof."""
        if self.hbm_gbytes_per_s <= 0:
            raise ValueError("bandwidth must be positive")
        return self.compute_flops_per_s / self.bandwidth_bytes_per_s


@dataclass
class Measurement:
    """One timed piece of work, in the terms the roofline needs."""
    flops: int
    bytes_moved: int
    seconds: float

    def __post_init__(self):
        if self.bytes_moved <= 0:
            raise ValueError("bytes_moved must be positive")
        if self.seconds <= 0:
            raise ValueError("seconds must be positive")

    @property
    def arithmetic_intensity(self) -> float:
        return self.flops / self.bytes_moved


@dataclass
class DecodeStep:
    """One decode step, described by what it has to move and compute."""
    weight_bytes: int
    kv_bytes_read: int
    parameters: int
    batch: int = 1

    def __post_init__(self):
        if self.batch < 1:
            raise ValueError("batch must be at least 1")

    @property
    def bytes_moved(self) -> int:
        return self.weight_bytes + self.kv_bytes_read

    @property
    def flops(self) -> int:
        return FLOPS_PER_PARAMETER * self.parameters * self.batch

    @property
    def arithmetic_intensity(self) -> float:
        """Near 1 at batch 1, which is why decode waits on memory.

        Batching multiplies the flops without moving more weights, so this
        rises with batch size: throughput improves while a single request's
        latency does not.
        """
        return self.flops / self.bytes_moved

    def as_dict(self) -> dict:
        return {"bytes_moved": self.bytes_moved, "flops": self.flops,
                "arithmetic_intensity": self.arithmetic_intensity,
                "batch": self.batch}


def place(measurement: Measurement, peaks: DevicePeaks) -> dict:
    """Where one measurement sits relative to both roofs."""
    intensity = measurement.arithmetic_intensity
    achieved_tflops = rate_tflops(measurement.flops, measurement.seconds)
    achieved_gbs = rate_gbytes_per_s(measurement.bytes_moved, measurement.seconds)
    bandwidth_roof_tflops = (intensity * peaks.bandwidth_bytes_per_s) / FLOPS_PER_TFLOP
    roof_tflops = min(peaks.fp16_tensor_tflops, bandwidth_roof_tflops)
    return {
        "arithmetic_intensity": intensity,
        "ridge_point": peaks.ridge_point,
        "bound_by": "memory" if intensity < peaks.ridge_point else "compute",
        "achieved_tflops": achieved_tflops,
        "achieved_gbytes_per_s": achieved_gbs,
        "roof_tflops": roof_tflops,
        "fraction_of_roof": achieved_tflops / roof_tflops if roof_tflops > 0 else 0.0,
        "fraction_of_bandwidth": achieved_gbs / peaks.hbm_gbytes_per_s,
        "peaks_source": peaks.source,
    }


def predicted_decode_tokens_per_s(weight_bytes: int, hbm_gbytes_per_s: float) -> float:
    """Bandwidth ceiling on decode: one full weight sweep per token."""
    if weight_bytes <= 0:
        raise ValueError("weight_bytes must be positive")
    return hbm_gbytes_per_s * BYTES_PER_GB / weight_bytes
