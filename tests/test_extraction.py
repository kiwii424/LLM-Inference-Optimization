"""Answer extraction, both methods, including the ugly outputs."""

import pytest

from llmperf.mcqa import extract


class FakeTokenizer:
    """Maps a string to a deterministic id, enough to exercise letter lookup."""

    def encode(self, text, add_special_tokens=False):
        return [1000 + ord(text.strip()) + (500 if text.startswith(" ") else 0)]


@pytest.mark.parametrize("output,expected", [
    ("A", "A"), ("B", "B"), (" C ", "C"), ("d", "D"),
    ("The answer is C", "C"), ("A. Congo red", "A"), ("\n\nB\n", "B"),
])
def test_generative_extraction_finds_the_letter(output, expected):
    result = extract.from_text(output)
    assert result["letter"] == expected
    assert result["parsed"]


@pytest.mark.parametrize("output", ["", "   ", "no letter here", "12345", None])
def test_unparseable_output_is_recorded_as_a_failure(output):
    """A guessed letter still counts, but the failure must stay visible."""
    result = extract.from_text(output)
    assert result["letter"] == extract.FALLBACK
    assert not result["parsed"]


def test_first_letter_wins():
    assert extract.from_text("B then C")["letter"] == "B"


def test_parse_failure_rate():
    records = [extract.from_text(x) for x in ["A", "B", "junk", ""]]
    assert extract.parse_failure_rate(records) == pytest.approx(0.5)
    assert extract.parse_failure_rate([]) == 0.0


def test_letter_ids_cover_both_spellings():
    ids = extract.letter_token_ids(FakeTokenizer())
    assert set(ids) == set(extract.LETTERS)
    assert all(len(v) == 2 for v in ids.values())


def test_logit_extraction_picks_the_highest_scoring_letter():
    ids = {"A": [0], "B": [1], "C": [2], "D": [3]}
    result = extract.from_logits([0.1, 0.2, 9.0, 0.3], ids)
    assert result["letter"] == "C"
    assert result["parsed"]
    assert result["margin"] == pytest.approx(8.7)


def test_logit_extraction_takes_the_best_spelling():
    ids = {"A": [0, 4], "B": [1], "C": [2], "D": [3]}
    result = extract.from_logits([0.0, 1.0, 0.0, 0.0, 5.0], ids)
    assert result["letter"] == "A"


def test_logit_extraction_never_fails_to_parse():
    ids = {"A": [0], "B": [1], "C": [2], "D": [3]}
    assert extract.from_logits([0.0, 0.0, 0.0, 0.0], ids)["parsed"]
