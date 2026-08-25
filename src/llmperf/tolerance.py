"""Tolerance policy for kernel correctness.

A fixed epsilon does not work here: absolute error grows with sequence
length, so any constant is either vacuous at S=8192 or fails at S=128.
Instead a kernel passes when its error against the fp64 result is no worse
than a small multiple of the error torch SDPA makes on the same inputs. The
threshold moves with the shape because the baseline moves with the shape.
"""

from dataclasses import dataclass

DEFAULT_K = 2.0


@dataclass
class ToleranceVerdict:
    passed: bool
    ratio: float          # our error divided by the SDPA baseline error
    k: float              # the multiple allowed
    ours: float           # our error against fp64
    baseline: float       # SDPA error against fp64
    noise_floor: float    # fp32 error against fp64, for context
    reason: str

    def as_dict(self) -> dict:
        return {"passed": self.passed, "ratio": self.ratio, "k": self.k,
                "err_ours": self.ours, "err_sdpa": self.baseline,
                "err_noise_floor": self.noise_floor, "reason": self.reason}


def check(ours: float, baseline: float, noise_floor: float,
          k: float = DEFAULT_K) -> ToleranceVerdict:
    """Compare one error metric against the SDPA baseline for the same inputs."""
    if ours != ours:  # NaN
        return ToleranceVerdict(False, float("inf"), k, ours, baseline,
                                noise_floor, "kernel produced NaN")
    if baseline <= 0.0:
        # SDPA was exact, so fall back to the fp32 noise floor
        floor = max(noise_floor, 1e-12)
        ratio = ours / floor
        passed = ours <= k * floor
        return ToleranceVerdict(passed, ratio, k, ours, baseline, noise_floor,
                                "baseline exact, compared against noise floor")
    ratio = ours / baseline
    passed = ours <= k * baseline
    reason = "within k times the SDPA error" if passed else "worse than k times the SDPA error"
    return ToleranceVerdict(passed, ratio, k, ours, baseline, noise_floor, reason)
