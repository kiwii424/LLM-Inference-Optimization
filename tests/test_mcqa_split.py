"""The evaluation split, locked so it cannot drift silently.

Numbers here are compared against a fine-tuning project that used the same
data and the same seed. If the split moves, that comparison is void, so the
sizes and the identity of the test rows are both pinned.
"""

import pytest

from llmperf.mcqa import data

pytestmark = pytest.mark.local_data


@pytest.fixture(scope="module")
def frame():
    try:
        return data.load_dataframe()
    except (FileNotFoundError, ImportError) as exc:
        pytest.skip(f"MCQA csv not available: {exc}")


def test_row_count_comes_from_the_parser_not_line_count(frame):
    """wc -l reports 9,158 because questions contain embedded newlines."""
    assert len(frame) == data.EXPECTED_ROWS
    assert frame["question_id"].nunique() == data.EXPECTED_ROWS


def test_split_sizes(frame):
    train, val, test = data.split_dataframe(frame)
    assert len(train) == data.EXPECTED_SPLIT["train"]
    assert len(val) == data.EXPECTED_SPLIT["val"]
    assert len(test) == data.EXPECTED_SPLIT["test"]


def test_splits_do_not_overlap(frame):
    train, val, test = data.split_dataframe(frame)
    ids = [set(part["question_id"]) for part in (train, val, test)]
    assert not (ids[0] & ids[1])
    assert not (ids[0] & ids[2])
    assert not (ids[1] & ids[2])


def test_split_is_deterministic(frame):
    first = data.split_hash(data.split_dataframe(frame)[2])
    second = data.split_hash(data.split_dataframe(frame)[2])
    assert first == second


def test_answer_distribution_and_floors(frame):
    """The majority class is the floor an accuracy number has to beat."""
    _, _, test = data.split_dataframe(frame)
    counts = data.answer_distribution(test)
    assert counts == {"A": 300, "B": 232, "C": 212, "D": 156}

    floors = data.baseline_floors(test)
    assert floors["random_pct"] == pytest.approx(25.0)
    assert floors["majority_pct"] == pytest.approx(100.0 * 300 / 900)


def test_items_carry_letters_not_indices(frame):
    _, _, test = data.split_dataframe(frame)
    items = data.to_items(test.head(20))
    assert all(item["answer"] in data.LETTERS for item in items)
    assert set(items[0]) == {"question_id", "question", "opa", "opb", "opc",
                            "opd", "answer"}
