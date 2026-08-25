"""The tolerance policy: error relative to what torch SDPA itself achieves."""

from llmperf import tolerance


def test_accepts_error_close_to_the_baseline():
    verdict = tolerance.check(ours=1.5e-3, baseline=1.0e-3, noise_floor=1e-7)
    assert verdict.passed
    assert verdict.ratio == 1.5


def test_rejects_error_far_above_the_baseline():
    verdict = tolerance.check(ours=1.0e-2, baseline=1.0e-3, noise_floor=1e-7)
    assert not verdict.passed
    assert verdict.ratio == 10.0


def test_boundary_is_inclusive():
    assert tolerance.check(ours=2.0e-3, baseline=1.0e-3, noise_floor=1e-7).passed
    assert not tolerance.check(ours=2.001e-3, baseline=1.0e-3, noise_floor=1e-7).passed


def test_nan_never_passes():
    verdict = tolerance.check(ours=float("nan"), baseline=1.0e-3, noise_floor=1e-7)
    assert not verdict.passed
    assert "NaN" in verdict.reason


def test_exact_baseline_falls_back_to_the_noise_floor():
    """When SDPA is exact, the fp32 noise floor becomes the reference."""
    verdict = tolerance.check(ours=1.5e-7, baseline=0.0, noise_floor=1e-7)
    assert verdict.passed
    assert not tolerance.check(ours=1.0e-5, baseline=0.0, noise_floor=1e-7).passed


def test_threshold_scales_with_the_baseline():
    """A fixed epsilon would fail this: the same ratio passes at both scales."""
    small = tolerance.check(ours=2e-4, baseline=1e-4, noise_floor=1e-8)
    large = tolerance.check(ours=2e-1, baseline=1e-1, noise_floor=1e-8)
    assert small.passed and large.passed
    assert small.ratio == large.ratio


def test_verdict_serializes_for_the_artifact():
    doc = tolerance.check(1e-3, 1e-3, 1e-7).as_dict()
    assert set(doc) >= {"passed", "ratio", "err_ours", "err_sdpa", "err_noise_floor"}
