"""Timing harness.

Two things make GPU timings lie: measuring a cold cache, and averaging. This
module flushes L2 between trials so small shapes do not report cache
bandwidth, and reports percentiles because a mean hides the tail that
matters for latency claims.
"""

from dataclasses import dataclass, field
from typing import Callable, Optional

from .units import rate_gbytes_per_s, rate_tflops

DEFAULT_WARMUP = 25
DEFAULT_MIN_TRIALS = 100
DEFAULT_MIN_SECONDS = 2.0


def percentile(sorted_values, q: float) -> float:
    """Linear-interpolated percentile; input must already be sorted."""
    if not sorted_values:
        raise ValueError("no samples")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    frac = pos - low
    return sorted_values[low] * (1 - frac) + sorted_values[high] * frac


@dataclass
class TimingResult:
    trials_ms: list = field(default_factory=list)
    warmup: int = DEFAULT_WARMUP

    @property
    def n(self) -> int:
        return len(self.trials_ms)

    def summary(self) -> dict:
        s = sorted(self.trials_ms)
        mean = sum(s) / len(s)
        var = sum((x - mean) ** 2 for x in s) / len(s)
        return {
            "trials": len(s),
            "warmup": self.warmup,
            "min_ms": s[0],
            "p50_ms": percentile(s, 0.50),
            "p90_ms": percentile(s, 0.90),
            "p99_ms": percentile(s, 0.99),
            "max_ms": s[-1],
            "mean_ms": mean,
            "stddev_ms": var ** 0.5,
        }


class L2Flusher:
    """Writes a buffer larger than L2 between trials.

    Without this, a small kernel run back to back measures data that never
    left cache, which flatters every version equally and hides the memory
    traffic the early rungs are supposed to expose.
    """

    def __init__(self, device=None, size_mb: int = 128):
        import torch
        self._torch = torch
        self.buffer = torch.empty(size_mb * 1024 * 1024, dtype=torch.int8, device=device)

    def flush(self) -> None:
        self.buffer.zero_()


def benchmark(fn: Callable[[], object], *, warmup: int = DEFAULT_WARMUP,
              min_trials: int = DEFAULT_MIN_TRIALS,
              min_seconds: float = DEFAULT_MIN_SECONDS,
              flusher: Optional[L2Flusher] = None,
              device=None) -> TimingResult:
    """Time `fn` with CUDA events, one event pair per trial."""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)

    result = TimingResult(warmup=warmup)
    elapsed = 0.0
    while result.n < min_trials or elapsed < min_seconds:
        if flusher is not None:
            flusher.flush()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize(device)
        ms = start.elapsed_time(end)
        result.trials_ms.append(ms)
        elapsed += ms / 1000.0
    return result


def benchmark_with_clock(fn: Callable[[], object], clock: Callable[[], float],
                         *, warmup: int = DEFAULT_WARMUP,
                         min_trials: int = DEFAULT_MIN_TRIALS,
                         min_seconds: float = DEFAULT_MIN_SECONDS) -> TimingResult:
    """Same loop driven by an injected clock, so the logic is testable on CPU.

    `clock` returns milliseconds and is read before and after each call.
    """
    for _ in range(warmup):
        fn()

    result = TimingResult(warmup=warmup)
    elapsed = 0.0
    while result.n < min_trials or elapsed < min_seconds:
        t0 = clock()
        fn()
        ms = clock() - t0
        result.trials_ms.append(ms)
        elapsed += ms / 1000.0
    return result


def derived_metrics(p50_ms: float, flops: int, bytes_moved: int) -> dict:
    """Achieved rates at the median, for placing a version on a roofline."""
    seconds = p50_ms / 1000.0
    if seconds <= 0:
        return {"tflops": 0.0, "gbytes_per_s": 0.0}
    return {
        "tflops": rate_tflops(flops, seconds),
        "gbytes_per_s": rate_gbytes_per_s(bytes_moved, seconds),
    }
