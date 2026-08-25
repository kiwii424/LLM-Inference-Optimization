"""Turning model output into an answer letter.

Two methods, both reported. Generative extraction matches the original
fine-tuning project, so its numbers stay comparable. Logit extraction reads
the first generated position directly, which is deterministic, cheaper, and
cannot fail to parse. Parse failures are counted rather than hidden: a
quantized model often loses answer formatting before it loses knowledge, and
silently guessing a letter would erase that signal.
"""

import re

LETTERS = ("A", "B", "C", "D")
FALLBACK = "A"

# a letter standing alone is the answer; a letter inside a word is not
_STANDALONE_RE = re.compile(r"\b([ABCD])\b")
_ANY_LETTER_RE = re.compile(r"([ABCD])")


def from_text(output: str) -> dict:
    """Answer letter from the newly generated text.

    A standalone letter wins. Only if there is none does this fall back to
    the first A-D character anywhere, which is what the fine-tuning project
    did; without the standalone pass, "The answer is C" scores as A because
    of the A in ANSWER.
    """
    if output is None:
        return {"letter": FALLBACK, "parsed": False, "raw": ""}
    upper = output.upper()
    match = _STANDALONE_RE.search(upper) or _ANY_LETTER_RE.search(upper)
    if match:
        return {"letter": match.group(1), "parsed": True, "raw": output}
    return {"letter": FALLBACK, "parsed": False, "raw": output}


def letter_token_ids(tokenizer) -> dict:
    """Token id per answer letter for logit extraction.

    The model writes the letter immediately after a newline, so the letter is
    tokenized without a leading space. Both spellings are collected and the
    caller scores whichever the tokenizer actually produces.
    """
    ids = {}
    for letter in LETTERS:
        candidates = []
        for text in (letter, " " + letter):
            encoded = tokenizer.encode(text, add_special_tokens=False)
            if encoded:
                candidates.append(encoded[0])
        if not candidates:
            raise ValueError(f"tokenizer produced no id for {letter}")
        ids[letter] = candidates
    return ids


def from_logits(logits_row, letter_ids: dict) -> dict:
    """Argmax over the four answer letters at the first generated position.

    logits_row supports indexing by token id and float conversion, which
    covers a torch tensor, a numpy array, and a plain list.
    """
    scores = {}
    for letter, ids in letter_ids.items():
        scores[letter] = max(float(logits_row[i]) for i in ids)
    best = max(scores, key=scores.get)
    ordered = sorted(scores.values(), reverse=True)
    margin = ordered[0] - ordered[1] if len(ordered) > 1 else 0.0
    return {"letter": best, "parsed": True, "scores": scores, "margin": margin}


def parse_failure_rate(records: list) -> float:
    """Share of items where generative extraction found no letter."""
    if not records:
        return 0.0
    failures = sum(1 for r in records if not r.get("parsed", True))
    return failures / len(records)
