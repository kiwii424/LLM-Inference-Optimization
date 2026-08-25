"""Roofline placement, and the arithmetic behind the decode answer."""

import pytest

from llmperf import roofline

# stand-in peaks; real ones are measured on the pod
PEAKS = roofline.DevicePeaks(hbm_gbytes_per_s=1000.0, fp16_tensor_tflops=165.0,
                             source="test fixture")


def test_ridge_point():
    assert PEAKS.ridge_point == pytest.approx(165.0)


def test_low_intensity_work_is_memory_bound():
    """One flop per byte sits far below the ridge, which is the decode case."""
    placement = roofline.place(
        roofline.Measurement(flops=1_000_000_000, bytes_moved=1_000_000_000,
                             seconds=0.01), PEAKS)
    assert placement["arithmetic_intensity"] == pytest.approx(1.0)
    assert placement["bound_by"] == "memory"


def test_high_intensity_work_is_compute_bound():
    placement = roofline.place(
        roofline.Measurement(flops=1_000_000_000_000, bytes_moved=1_000_000_000,
                             seconds=0.01), PEAKS)
    assert placement["arithmetic_intensity"] == pytest.approx(1000.0)
    assert placement["bound_by"] == "compute"


def test_decode_intensity_is_near_one_at_batch_one():
    """Every weight is read to produce a single token."""
    step = roofline.DecodeStep(weight_bytes=2_000_000_000,
                               kv_bytes_read=100_000_000,
                               parameters=1_000_000_000)
    assert step.arithmetic_intensity < 2.0


def test_batching_raises_intensity_without_moving_more_weights():
    """The reason batching helps throughput but not single-request latency."""
    one = roofline.DecodeStep(2_000_000_000, 100_000_000, 1_000_000_000)
    many = roofline.DecodeStep(2_000_000_000, 100_000_000, 1_000_000_000, batch=32)
    assert many.bytes_moved == one.bytes_moved
    assert many.arithmetic_intensity == pytest.approx(32 * one.arithmetic_intensity)


def test_predicted_decode_rate_from_bandwidth():
    """A 2 GB model on 1000 GB/s cannot exceed 500 tokens per second."""
    assert roofline.predicted_decode_tokens_per_s(2_000_000_000, 1000.0) == pytest.approx(500.0)


def test_measurement_rejects_impossible_inputs():
    with pytest.raises(ValueError):
        roofline.Measurement(flops=10, bytes_moved=0, seconds=1.0)
    with pytest.raises(ValueError):
        roofline.Measurement(flops=10, bytes_moved=10, seconds=0.0)


def test_decode_step_rejects_empty_batch():
    with pytest.raises(ValueError):
        roofline.DecodeStep(weight_bytes=1, kv_bytes_read=1, parameters=1, batch=0)
