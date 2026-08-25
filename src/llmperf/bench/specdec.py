"""Speculative decoding configurations.

The sweep is built to find where speculation stops paying, not just to show
that it can pay. Two mechanisms push it negative and each gets its own axis:
acceptance falls on prompts the draft model cannot predict, and the target
model runs out of spare capacity once the batch is large enough that its
verify step is no longer nearly free.
"""

from dataclasses import dataclass

DRAFT_LENGTHS = (1, 3, 5, 8)
CONCURRENCIES = (1, 4, 16, 32)


@dataclass
class SpecConfig:
    label: str
    target_model: str
    draft_model: str = None      # None means the n-gram proposer
    num_speculative_tokens: int = 5
    ngram_prompt_lookup_max: int = 4

    def vllm_kwargs(self) -> dict:
        """Speculative settings for the engine.

        vLLM has changed this key more than once across releases, so it is
        pinned at pod preflight and only this function needs updating.
        """
        spec = {"num_speculative_tokens": self.num_speculative_tokens}
        if self.draft_model:
            spec["model"] = self.draft_model
        else:
            spec["method"] = "ngram"
            spec["prompt_lookup_max"] = self.ngram_prompt_lookup_max
        return {"speculative_config": spec}


def draft_model_configs(target: str = "meta-llama/Llama-3.2-3B-Instruct",
                        draft: str = "meta-llama/Llama-3.2-1B-Instruct") -> list:
    """A 3B target checked by a 1B draft, at several draft lengths."""
    return [SpecConfig(label=f"draft{n}", target_model=target, draft_model=draft,
                       num_speculative_tokens=n) for n in DRAFT_LENGTHS]


def ngram_configs(target: str = "meta-llama/Llama-3.2-1B-Instruct") -> list:
    """Prompt-lookup drafting: no draft model, so acceptance is the only variable."""
    return [SpecConfig(label=f"ngram{n}", target_model=target, draft_model=None,
                       num_speculative_tokens=n) for n in DRAFT_LENGTHS]


def prompt_families() -> dict:
    """Two workloads with opposite acceptance behavior.

    In-domain MCQA answers are short and highly constrained, so a draft
    guesses well. Open-ended generation is the opposite, which is where the
    crossover should show up first.
    """
    return {
        "in_domain_mcqa": "MCQA prompts from the evaluation split",
        "open_ended": "free-form generation prompts",
    }


def speedup(baseline_tokens_per_s: float, spec_tokens_per_s: float) -> float:
    if baseline_tokens_per_s <= 0:
        raise ValueError("baseline throughput must be positive")
    return spec_tokens_per_s / baseline_tokens_per_s


def crossover_point(rows: list) -> dict:
    """First concurrency where speculation stops beating the baseline.

    rows: dicts with `concurrency` and `speedup`. Returns the concurrency
    where speedup crosses 1.0, or reports that it never does.
    """
    ordered = sorted(rows, key=lambda r: r["concurrency"])
    for prev, cur in zip(ordered, ordered[1:]):
        if prev["speedup"] >= 1.0 > cur["speedup"]:
            return {"crosses": True, "last_useful_concurrency": prev["concurrency"],
                    "first_harmful_concurrency": cur["concurrency"]}
    if ordered and ordered[0]["speedup"] < 1.0:
        return {"crosses": True, "last_useful_concurrency": None,
                "first_harmful_concurrency": ordered[0]["concurrency"],
                "note": "already slower at the smallest concurrency tested"}
    return {"crosses": False, "note": "still faster at every concurrency tested"}
