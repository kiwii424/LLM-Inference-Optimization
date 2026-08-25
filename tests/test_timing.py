"""The timing harness, driven by an injected clock so it runs on CPU."""

import pytest

from llmperf import timing


class FakeClock:
    """Returns a preset duration per call, in milliseconds."""

    def __init__(self, durations):
        self.durations = list(durations)
        self.now = 0.0
        self.reads = 0
        self._pending = None

    def __call__(self):
        self.reads += 1
        if self._pending is None:
            self._pending = self.durations.pop(0) if self.durations else 1.0
            return self.now
        self.now += self._pending
        self._pending = None
        return self.now


def test_percentiles_interpolate():
    values = [float(i) for i in range(1, 101)]
    assert timing.percentile(values, 0.5) == pytest.approx(50.5)
    assert timing.percentile(values, 0.99) == pytest.approx(99.01)
    assert timing.percentile(values, 0.0) == 1.0
    assert timing.percentile(values, 1.0) == 100.0


def test_percentile_of_single_sample():
    assert timing.percentile([7.0], 0.99) == 7.0


def test_percentile_rejects_empty():
    with pytest.raises(ValueError):
        timing.percentile([], 0.5)


def test_summary_reports_tail_not_just_mean():
    result = timing.TimingResult(trials_ms=[1.0] * 99 + [100.0])
    summary = result.summary()
    assert summary["p50_ms"] == pytest.approx(1.0)
    assert summary["p99_ms"] > 1.0
    assert summary["max_ms"] == 100.0
    assert summary["mean_ms"] > summary["p50_ms"]


def test_warmup_calls_are_not_recorded():
    calls = []
    clock = FakeClock([2.0] * 200)
    result = timing.benchmark_with_clock(lambda: calls.append(1), clock,
                                         warmup=25, min_trials=10, min_seconds=0.0)
    assert result.n == 10
    assert len(calls) == 35
    assert result.warmup == 25


def test_trial_count_respects_the_time_budget():
    """Fast calls keep going until the minimum elapsed time is reached."""
    clock = FakeClock([1.0] * 10000)
    result = timing.benchmark_with_clock(lambda: None, clock, warmup=0,
                                         min_trials=10, min_seconds=2.0)
    assert result.n >= 2000


def test_derived_metrics_are_rates():
    metrics = timing.derived_metrics(p50_ms=10.0, flops=2_000_000_000,
                                     bytes_moved=1_000_000_000)
    assert metrics["tflops"] == pytest.approx(0.2)
    assert metrics["gbytes_per_s"] == pytest.approx(100.0)


def test_derived_metrics_handle_zero_time():
    assert timing.derived_metrics(0.0, 10, 10)["tflops"] == 0.0
