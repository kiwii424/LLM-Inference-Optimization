"""The shape matrix, version limits, and the generation metric contract."""

import pytest

from llmperf import shapes
from llmperf.bench import metrics, specdec


def test_performance_matrix_is_deduplicated():
    names = [s.name for s in shapes.performance_matrix()]
    assert len(names) == len(set(names))


def test_correctness_matrix_includes_adversarial_shapes():
    tags = {s.tag for s in shapes.correctness_matrix()}
    assert {"ragged_seq", "single_token", "max_head_dim"} <= tags


def test_adversarial_shapes_avoid_tile_multiples():
    ragged = [s for s in shapes.adversarial_matrix() if s.tag == "ragged_seq"]
    assert ragged
    for shape in ragged:
        assert shape.seq_len % shapes.TILE_K != 0 or shape.seq_len % shapes.TILE_Q != 0


def test_causal_halves_the_flop_count():
    full = shapes.Shape(1, 8, 1024, 64, False, "fp16")
    causal = shapes.Shape(1, 8, 1024, 64, True, "fp16")
    assert causal.flops() == full.flops() // 2


def test_bytes_moved_counts_four_tensors():
    shape = shapes.Shape(1, 8, 1024, 64, False, "fp16")
    assert shape.bytes_moved() == 4 * 1 * 8 * 1024 * 64 * 2


def test_version_limits_match_the_kernel_guards():
    """v1 needs a power-of-two head_dim; v6 needs a multiple of 16 and fp16."""
    assert shapes.supported("attn_v1", shapes.Shape(1, 1, 128, 64, False, "fp16"))
    assert not shapes.supported("attn_v1", shapes.Shape(1, 1, 128, 80, False, "fp16"))
    assert not shapes.supported("attn_v6", shapes.Shape(1, 1, 128, 8, False, "fp16"))
    assert not shapes.supported("attn_v6", shapes.Shape(1, 1, 128, 64, False, "bf16"))
    assert shapes.supported("attn_v3", shapes.Shape(1, 1, 128, 80, False, "bf16"))


def test_v0_rejects_shapes_that_would_exhaust_vram():
    big = shapes.Shape(4, 32, 4096, 64, False, "fp16")
    assert not shapes.supported("attn_v0", big)
    assert shapes.supported("attn_v3", big)


def test_ttft_is_separate_from_the_decode_rate():
    """Total time over total tokens would blend prefill into decode."""
    trace = metrics.GenerationTrace(prompt_tokens=100,
                                    token_times=[1.0, 1.1, 1.2, 1.3, 1.4])
    assert trace.ttft_s == pytest.approx(1.0)
    assert trace.decode_seconds == pytest.approx(0.4)
    assert trace.decode_tokens_per_s == pytest.approx(10.0)

    naive = len(trace.token_times) / trace.total_seconds()
    assert naive < trace.decode_tokens_per_s


def test_single_token_generation_has_no_decode_rate():
    trace = metrics.GenerationTrace(prompt_tokens=10, token_times=[0.5])
    assert trace.ttft_s == 0.5
    assert trace.decode_tokens_per_s == 0.0


def test_summary_reports_percentiles_over_requests():
    traces = [metrics.GenerationTrace(10, [0.1 * (i + 1), 0.2 * (i + 1)])
              for i in range(5)]
    summary = metrics.summarize(traces, batch_size=5)
    assert summary["requests"] == 5
    assert summary["batch_size"] == 5
    assert summary["ttft_p99_ms"] >= summary["ttft_p50_ms"]
    assert summary["generated_tokens_total"] == 10


def test_summary_rejects_no_traces():
    with pytest.raises(ValueError):
        metrics.summarize([])


def test_speculative_crossover_is_detected():
    rows = [{"concurrency": 1, "speedup": 1.8}, {"concurrency": 4, "speedup": 1.3},
            {"concurrency": 16, "speedup": 0.9}, {"concurrency": 32, "speedup": 0.6}]
    result = specdec.crossover_point(rows)
    assert result["crosses"]
    assert result["last_useful_concurrency"] == 4
    assert result["first_harmful_concurrency"] == 16


def test_no_crossover_is_reported_honestly():
    rows = [{"concurrency": 1, "speedup": 1.8}, {"concurrency": 32, "speedup": 1.1}]
    assert not specdec.crossover_point(rows)["crosses"]


def test_ngram_config_needs_no_draft_model():
    config = specdec.ngram_configs()[0]
    assert config.draft_model is None
    assert "speculative_config" in config.vllm_kwargs()
