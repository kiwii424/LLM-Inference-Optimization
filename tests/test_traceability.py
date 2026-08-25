"""The traceability checker, exercised on fixtures.

This is the rule that fixes the gap in the previous CUDA repo, where a
headline runtime was real but its profiler output had been gitignored.
"""

import subprocess
import sys
from pathlib import Path

import check_traceability
import pytest

from llmperf import artifacts


def build_repo(tmp_path: Path, claimed: float, actual: float) -> Path:
    run = tmp_path / "results" / "GPU-X" / "route_a" / "run1"
    artifacts.Artifact(
        env={"gpu_name": "GPU-X", "torch": "2.5.0", "python": "3.11.9"},
        config={"route": "a", "rung": "attn_v3"},
        metrics={"p50_ms": actual},
        provenance={"git_sha": "abc1234", "argv": ["x"],
                    "started_utc": "2026-08-12T00:00:00Z"},
        status={"state": "ok"},
    ).write(run)

    tag = "<!-- src: results/GPU-X/route_a/run1/profile.yaml#metrics.p50_ms -->"
    (tmp_path / "README.md").write_text(
        f"# Fixture\n\nv3 reached {claimed} ms at this shape. {tag}\n")
    return tmp_path


def test_matching_number_passes(tmp_path):
    root = build_repo(tmp_path, claimed=1.25, actual=1.25)
    assert run_checker(root) == 0


def test_rounding_in_prose_is_allowed(tmp_path):
    root = build_repo(tmp_path, claimed=1.25, actual=1.2512)
    assert run_checker(root) == 0


def test_stale_number_fails(tmp_path):
    root = build_repo(tmp_path, claimed=1.25, actual=2.50)
    assert run_checker(root) == 1


def test_missing_artifact_fails(tmp_path):
    root = build_repo(tmp_path, claimed=1.25, actual=1.25)
    (root / "results" / "GPU-X" / "route_a" / "run1" / "profile.yaml").unlink()
    assert run_checker(root) == 1


def test_missing_key_fails(tmp_path):
    root = build_repo(tmp_path, claimed=1.25, actual=1.25)
    readme = root / "README.md"
    readme.write_text(readme.read_text().replace("metrics.p50_ms",
                                                 "metrics.nonexistent"))
    assert run_checker(root) == 1


def test_document_without_tags_passes(tmp_path):
    (tmp_path / "README.md").write_text("# Fixture\n\nNo numbers here yet.\n")
    assert run_checker(tmp_path) == 0


def test_claim_parsing_finds_the_number_next_to_the_tag():
    text = ("some prose\n"
            "v3 reached 1.83 ms. <!-- src: results/a/profile.yaml#metrics.p50_ms -->\n")
    claims = check_traceability.find_claims(text, Path("README.md"))
    assert len(claims) == 1
    assert claims[0]["claimed"] == pytest.approx(1.83)
    assert claims[0]["key"] == "metrics.p50_ms"
    assert claims[0]["line"] == 2


def run_checker(root: Path) -> int:
    """Run the script as a subprocess, the way the build does."""
    script = Path(check_traceability.__file__)
    out = subprocess.run([sys.executable, str(script), "--root", str(root), "--quiet"],
                         capture_output=True, text=True)
    return out.returncode


def test_example_tags_in_code_blocks_are_not_claims(tmp_path):
    """Documents show the tag format in a fence; that is not a measurement."""
    (tmp_path / "README.md").write_text(
        "# Fixture\n\n```\np50 was 1.83 ms "
        "<!-- src: results/gpu/route_a/run/profile.yaml#metrics.p50_ms -->\n```\n")
    assert run_checker(tmp_path) == 0


def test_repo_itself_passes(repo_root):
    """The real README must never carry a number without an artifact."""
    assert run_checker(repo_root) == 0
