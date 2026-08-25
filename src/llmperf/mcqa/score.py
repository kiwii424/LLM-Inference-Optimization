"""Scoring and the statistics that keep quantization deltas honest.

At 900 items an unpaired confidence interval is roughly three points wide,
which is larger than most quantization effects. Every level is evaluated on
the same items, so the comparison is paired: bootstrap the per-item
difference, and use McNemar's test on the disagreements. A delta that does
not clear its own interval is reported as unresolved, not as a win.
"""

import random
from dataclasses import dataclass


@dataclass
class Accuracy:
    correct: int
    total: int

    @property
    def value(self) -> float:
        return self.correct / self.total if self.total else 0.0

    @property
    def pct(self) -> float:
        return 100.0 * self.value

    def as_dict(self) -> dict:
        return {"correct": self.correct, "total": self.total, "accuracy_pct": self.pct}


def correctness_vector(predictions: list, truths: list) -> list:
    """1 per item the model got right. The unit every statistic works on."""
    if len(predictions) != len(truths):
        raise ValueError("predictions and truths must be the same length")
    return [1 if p == t else 0 for p, t in zip(predictions, truths)]


def accuracy(correct: list) -> Accuracy:
    return Accuracy(correct=sum(correct), total=len(correct))


def paired_bootstrap(correct_a: list, correct_b: list, resamples: int = 10000,
                     seed: int = 0, confidence: float = 0.95) -> dict:
    """Confidence interval on the accuracy difference, resampling items.

    Items are drawn together for both systems, which is what makes the
    interval narrower than two independent ones and what makes it correct
    for the same-questions comparison.
    """
    if len(correct_a) != len(correct_b):
        raise ValueError("both systems must be scored on the same items")
    n = len(correct_a)
    if n == 0:
        raise ValueError("no items to bootstrap")

    diffs = [a - b for a, b in zip(correct_a, correct_b)]
    observed = sum(diffs) / n

    rng = random.Random(seed)
    samples = []
    for _ in range(resamples):
        total = 0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        samples.append(total / n)
    samples.sort()

    tail = (1.0 - confidence) / 2.0
    low = samples[int(tail * (resamples - 1))]
    high = samples[int((1.0 - tail) * (resamples - 1))]
    return {
        "delta_pct": 100.0 * observed,
        "ci_low_pct": 100.0 * low,
        "ci_high_pct": 100.0 * high,
        "confidence": confidence,
        "resamples": resamples,
        "resolvable": not (low <= 0.0 <= high),
    }


def mcnemar(correct_a: list, correct_b: list) -> dict:
    """Exact test on the items where the two systems disagree.

    b: A right and B wrong. c: A wrong and B right. Items both got right or
    both got wrong carry no information about the difference.
    """
    if len(correct_a) != len(correct_b):
        raise ValueError("both systems must be scored on the same items")
    b = sum(1 for a, x in zip(correct_a, correct_b) if a == 1 and x == 0)
    c = sum(1 for a, x in zip(correct_a, correct_b) if a == 0 and x == 1)
    n = b + c

    if n == 0:
        return {"b": 0, "c": 0, "p_value": 1.0, "note": "systems never disagree"}

    # two-sided exact binomial test at p=0.5 over the discordant pairs
    from math import comb
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    p = min(1.0, 2.0 * tail)
    return {"b": b, "c": c, "p_value": p}


def agreement_matrix(correct_a: list, correct_b: list) -> dict:
    both = sum(1 for a, b in zip(correct_a, correct_b) if a == 1 and b == 1)
    only_a = sum(1 for a, b in zip(correct_a, correct_b) if a == 1 and b == 0)
    only_b = sum(1 for a, b in zip(correct_a, correct_b) if a == 0 and b == 1)
    neither = sum(1 for a, b in zip(correct_a, correct_b) if a == 0 and b == 0)
    return {"both_correct": both, "only_a": only_a, "only_b": only_b,
            "neither": neither}


def compare(correct_a: list, correct_b: list, label_a: str = "a",
            label_b: str = "b", seed: int = 0) -> dict:
    """Full comparison between two quantization levels on the same items."""
    acc_a, acc_b = accuracy(correct_a), accuracy(correct_b)
    boot = paired_bootstrap(correct_a, correct_b, seed=seed)
    verdict = ("resolved at this sample size" if boot["resolvable"]
               else "not resolvable at this sample size")
    return {
        "label_a": label_a, "label_b": label_b,
        "accuracy_a": acc_a.as_dict(), "accuracy_b": acc_b.as_dict(),
        "paired_bootstrap": boot,
        "mcnemar": mcnemar(correct_a, correct_b),
        "agreement": agreement_matrix(correct_a, correct_b),
        "verdict": verdict,
    }
