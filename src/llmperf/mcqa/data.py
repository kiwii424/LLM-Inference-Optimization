"""Dataset loading and the split.

The split is reproduced exactly from the fine-tuning project that first used
this data, so accuracy numbers here can be compared with that project's.
Row counts come from the CSV parser: some questions contain newlines inside
quoted fields, which makes wc -l report 9,158 for 9,000 rows.
"""

import hashlib
import os
from pathlib import Path

EXPECTED_ROWS = 9000
EXPECTED_SPLIT = {"train": 7200, "val": 900, "test": 900}
SPLIT_SEED = 42
LETTERS = ("A", "B", "C", "D")

REPO_ROOT = Path(__file__).resolve().parents[3]

# The dataset is not vendored: it belongs to the fine-tuning project. These
# are the places it has lived, newest first, resolved against the repo rather
# than the working directory so a CLI can run from anywhere.
CANDIDATE_PATHS = (
    "../../AI/Generative-Artificial-Intelligence/01-pathology-mcqa-lora/dataset/dataset.csv",
    "../../Python/Generative-Artificial-Intelligence/01-pathology-mcqa-lora/dataset/dataset.csv",
)


def dataset_path() -> Path:
    """LLMPERF_MCQA_CSV wins; otherwise take the first candidate that exists."""
    override = os.environ.get("LLMPERF_MCQA_CSV")
    if override:
        return Path(override)
    for candidate in CANDIDATE_PATHS:
        path = (REPO_ROOT / candidate).resolve()
        if path.exists():
            return path
    return (REPO_ROOT / CANDIDATE_PATHS[0]).resolve()


def load_dataframe(path: Path = None):
    import pandas as pd
    path = Path(path) if path else dataset_path()
    if not path.exists():
        raise FileNotFoundError(
            f"MCQA csv not found at {path}; set LLMPERF_MCQA_CSV to its location")
    df = pd.read_csv(path)
    required = {"question_id", "question", "opa", "opb", "opc", "opd", "ans"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"csv is missing columns: {sorted(missing)}")
    return df


def split_dataframe(df):
    """80/10/10 by two calls to train_test_split at seed 42, as in the original."""
    from sklearn.model_selection import train_test_split
    train, rest = train_test_split(df, test_size=0.2, random_state=SPLIT_SEED)
    val, test = train_test_split(rest, test_size=0.5, random_state=SPLIT_SEED)
    return train, val, test


def load_split(name: str = "test", path: Path = None):
    if name not in EXPECTED_SPLIT:
        raise ValueError(f"unknown split {name}")
    train, val, test = split_dataframe(load_dataframe(path))
    return {"train": train, "val": val, "test": test}[name]


def split_hash(df) -> str:
    """Hash of the sorted question ids, so a silent split change is caught."""
    ids = sorted(str(x) for x in df["question_id"].tolist())
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()[:16]


def answer_distribution(df) -> dict:
    """Answer counts. The majority class is the floor an accuracy must beat."""
    counts = {letter: 0 for letter in LETTERS}
    for value in df["ans"]:
        counts[LETTERS[int(value)]] += 1
    return counts


def baseline_floors(df) -> dict:
    """Random and majority-class accuracy for the report to print alongside."""
    counts = answer_distribution(df)
    total = sum(counts.values())
    return {
        "random_pct": 100.0 / len(LETTERS),
        "majority_pct": 100.0 * max(counts.values()) / total if total else 0.0,
        "counts": counts,
    }


def to_items(df) -> list:
    """Rows as plain dicts, so runners do not depend on pandas."""
    items = []
    for row in df.itertuples(index=False):
        items.append({
            "question_id": getattr(row, "question_id"),
            "question": getattr(row, "question"),
            "opa": getattr(row, "opa"), "opb": getattr(row, "opb"),
            "opc": getattr(row, "opc"), "opd": getattr(row, "opd"),
            "answer": LETTERS[int(getattr(row, "ans"))],
        })
    return items
