"""Scoring statistics, checked against hand-computed values."""

import pytest

from llmperf.mcqa import score


def test_accuracy():
    acc = score.accuracy([1, 1, 0, 1])
    assert acc.correct == 3
    assert acc.pct == pytest.approx(75.0)


def test_correctness_vector_requires_matching_lengths():
    with pytest.raises(ValueError):
        score.correctness_vector(["A"], ["A", "B"])


def test_bootstrap_recovers_a_known_difference():
    a = [1] * 500 + [0] * 500
    b = [1] * 400 + [0] * 600
    result = score.paired_bootstrap(a, b, resamples=2000, seed=1)
    assert result["delta_pct"] == pytest.approx(10.0)
    assert result["ci_low_pct"] < 10.0 < result["ci_high_pct"]
    assert result["resolvable"]


def test_bootstrap_reports_a_tiny_difference_as_unresolved():
    """The point of the interval: a 0.2 point gap at n=900 is noise."""
    a = [1] * 451 + [0] * 449
    b = [1] * 449 + [0] * 451
    result = score.paired_bootstrap(a, b, resamples=2000, seed=1)
    assert abs(result["delta_pct"]) < 1.0
    assert not result["resolvable"]


def test_bootstrap_is_deterministic_under_a_seed():
    a, b = [1, 0] * 50, [1, 1] * 50
    first = score.paired_bootstrap(a, b, resamples=500, seed=7)
    second = score.paired_bootstrap(a, b, resamples=500, seed=7)
    assert first == second


def test_identical_systems_have_zero_delta():
    a = [1, 0, 1, 1, 0] * 20
    result = score.paired_bootstrap(a, list(a), resamples=500, seed=0)
    assert result["delta_pct"] == 0.0
    assert not result["resolvable"]


def test_mcnemar_counts_only_disagreements():
    a = [1, 1, 0, 0, 1]
    b = [1, 0, 1, 0, 1]
    result = score.mcnemar(a, b)
    assert result["b"] == 1
    assert result["c"] == 1
    assert result["p_value"] == pytest.approx(1.0)


def test_mcnemar_on_a_one_sided_split():
    """Ten disagreements all favoring one system: p = 2 * (1/2)^10."""
    a = [1] * 10
    b = [0] * 10
    result = score.mcnemar(a, b)
    assert result["b"] == 10 and result["c"] == 0
    assert result["p_value"] == pytest.approx(2.0 / 1024)


def test_mcnemar_without_disagreements():
    result = score.mcnemar([1, 0, 1], [1, 0, 1])
    assert result["p_value"] == 1.0


def test_agreement_matrix_partitions_every_item():
    a = [1, 1, 0, 0]
    b = [1, 0, 1, 0]
    matrix = score.agreement_matrix(a, b)
    assert matrix == {"both_correct": 1, "only_a": 1, "only_b": 1, "neither": 1}
    assert sum(matrix.values()) == len(a)


def test_compare_bundles_everything_the_report_needs():
    a = [1] * 450 + [0] * 450
    b = [1] * 440 + [0] * 460
    result = score.compare(a, b, "fp16", "nf4", seed=0)
    assert set(result) >= {"accuracy_a", "accuracy_b", "paired_bootstrap",
                           "mcnemar", "agreement", "verdict"}
    assert result["label_a"] == "fp16"
