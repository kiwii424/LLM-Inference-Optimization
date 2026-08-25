#!/usr/bin/env python3
"""Style gate for tracked files.

Three rules, all mechanical:

  1. Source and documents are ASCII. This catches emoji, smart quotes, and
     the em dash, which are the fastest visual tells of generated text.
  2. Markdown paragraphs are one line each. Wrapping to a column width makes
     diffs noisy and reflows badly on GitHub.
  3. No trailing whitespace, and files end with a newline.
"""

import argparse
import subprocess
import sys
import unicodedata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

TEXT_SUFFIXES = {".py", ".md", ".cu", ".cuh", ".h", ".cpp", ".sh", ".toml",
                 ".txt", ".html", ".yaml", ".yml", ".cfg"}


def tracked_files(root: Path) -> list:
    out = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True)
    if out.returncode != 0:
        return sorted(p for p in root.rglob("*") if p.is_file())
    return [root / line for line in out.stdout.splitlines() if line]


def describe(char: str) -> str:
    try:
        name = unicodedata.name(char)
    except ValueError:
        name = "unnamed"
    return f"U+{ord(char):04X} {name}"


def check_ascii(path: Path, text: str) -> list:
    problems = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for char in line:
            if ord(char) > 127:
                problems.append(f"{path}:{lineno}: non-ascii {describe(char)}")
                break
    return problems


def check_markdown_wrapping(path: Path, text: str) -> list:
    """Flag paragraph lines that were broken to fit a column width.

    A paragraph line that ends mid-sentence and is followed by more prose was
    almost certainly wrapped. Headings, list items, tables, and code blocks
    are left alone.
    """
    problems = []
    lines = text.splitlines()
    in_code = False
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code or not stripped:
            continue
        if stripped[0] in "#|-*>" or stripped[:2].rstrip(".").isdigit():
            continue
        following = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if not following or following[0] in "#|-*>`":
            continue
        if stripped[-1] not in ".:!?)":
            problems.append(f"{path}:{i + 1}: wrapped paragraph line")
    return problems


def check_whitespace(path: Path, text: str) -> list:
    problems = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if line.rstrip() != line:
            problems.append(f"{path}:{lineno}: trailing whitespace")
    if text and not text.endswith("\n"):
        problems.append(f"{path}: no newline at end of file")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(REPO_ROOT))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)

    problems, checked = [], 0
    for path in tracked_files(root):
        if path.suffix not in TEXT_SUFFIXES or not path.exists():
            continue
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            problems.append(f"{path}: not valid utf-8")
            continue
        checked += 1
        rel = path.relative_to(root)
        problems += check_ascii(rel, text)
        problems += check_whitespace(rel, text)
        if path.suffix == ".md":
            problems += check_markdown_wrapping(rel, text)

    if not args.quiet:
        print(f"style: checked {checked} files")
    for problem in problems:
        print(f"FAIL {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
