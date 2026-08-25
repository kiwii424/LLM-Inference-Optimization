#!/usr/bin/env python3
"""Verify that every documented number comes from a committed artifact.

Numbers in the README and the report carry a source tag:

    p50 was 1.83 ms <!-- src: results/RTX-4090/route_a/<run>/profile.yaml#metrics.p50_ms -->

This script resolves each tag and compares the value in the prose with the
value in the artifact. It runs in the test suite, so a stale number fails the
build instead of sitting in the README. The rule exists because the previous
CUDA repo published a headline runtime whose profiler output had been
gitignored.
"""

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from llmperf import artifacts  # noqa: E402

DOCUMENTS = ("README.md", "report/REPORT.md", "kernels/attention/README.md",
             "docs/FINDINGS.md")

TAG = re.compile(r"<!--\s*src:\s*(?P<path>[^#\s]+)#(?P<key>[\w.\[\]]+)\s*-->")
# the claim is the last number written before the tag, so a version name like
# v3 earlier in the sentence is not mistaken for the measurement
NUMBERS = re.compile(r"-?\d+(?:\.\d+)?")

TOLERANCE = 0.005  # rounding in prose is fine; drift is not


def strip_code_blocks(text: str) -> str:
    """Blank out fenced blocks, keeping line numbers intact.

    Documents show the tag format inside a code fence; those examples are
    illustrations, not claims about a measurement.
    """
    lines = text.split("\n")
    in_fence = False
    for i, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            lines[i] = ""
        elif in_fence:
            lines[i] = ""
    return "\n".join(lines)


def find_claims(text: str, source: Path) -> list:
    """Every tagged number outside code blocks, with the value next to it."""
    claims = []
    text = strip_code_blocks(text)
    for match in TAG.finditer(text):
        prefix = text[:match.start()]
        line_start = prefix.rfind("\n") + 1
        line = prefix[line_start:]
        numbers = NUMBERS.findall(line)
        claims.append({
            "document": str(source),
            "line": prefix.count("\n") + 1,
            "artifact": match.group("path"),
            "key": match.group("key"),
            "claimed": float(numbers[-1]) if numbers else None,
            "text": line.strip()[-90:],
        })
    return claims


def check_claim(claim: dict, root: Path) -> str:
    path = root / claim["artifact"]
    if not path.exists():
        return f"artifact missing: {claim['artifact']}"
    try:
        actual = artifacts.read_metric(path, claim["key"])
    except KeyError as exc:
        return str(exc)

    if claim["claimed"] is None:
        return "no number found next to the tag"
    if not isinstance(actual, (int, float)):
        return f"{claim['key']} is not a number: {type(actual).__name__}"

    if actual == 0:
        drift_ok = abs(claim["claimed"]) < 1e-9
    else:
        drift_ok = abs(actual - claim["claimed"]) / abs(actual) <= TOLERANCE
    if not drift_ok:
        return f"document says {claim['claimed']}, artifact says {actual}"
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(REPO_ROOT))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)

    claims = []
    for name in DOCUMENTS:
        path = root / name
        if path.exists():
            claims.extend(find_claims(path.read_text(), Path(name)))

    if not claims:
        if not args.quiet:
            print("no tagged numbers yet; nothing to verify")
        return 0

    failures = []
    for claim in claims:
        problem = check_claim(claim, root)
        if problem:
            failures.append((claim, problem))

    if not args.quiet:
        print(f"checked {len(claims)} tagged numbers across {len(DOCUMENTS)} documents")
    for claim, problem in failures:
        print(f"FAIL {claim['document']}:{claim['line']}: {problem}", file=sys.stderr)
        print(f"     {claim['text']}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
