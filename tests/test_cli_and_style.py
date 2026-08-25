"""The dry-run plan, the style gate, and clean skipping without CUDA."""

import subprocess
import sys

import pytest

CLIS = ["inference/a0_kernel_ladder.py", "inference/b0_hf_baseline.py",
        "inference/b1_kv_cache.py", "inference/b2_vllm.py",
        "inference/eval_mcqa.py"]


def run(repo_root, args):
    return subprocess.run(args, cwd=repo_root, capture_output=True, text=True)


@pytest.mark.parametrize("cli", CLIS)
def test_dry_run_exits_clean_and_prints_a_plan(repo_root, cli):
    """Every CLI must describe its plan without importing torch or vLLM."""
    result = run(repo_root, [sys.executable, cli, "--dry-run"])
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip()
    assert "artifacts:" in result.stdout


def test_run_all_dry_run_covers_both_routes(repo_root):
    result = run(repo_root, ["bash", "scripts/run_all.sh", "--dry-run"])
    assert result.returncode == 0, result.stderr
    assert "route a" in result.stdout
    assert "route b" in result.stdout
    assert "kernel ladder" in result.stdout


def test_run_all_rejects_unknown_arguments(repo_root):
    assert run(repo_root, ["bash", "scripts/run_all.sh", "--nope"]).returncode == 2


def test_style_gate_passes_on_the_repo(repo_root):
    result = run(repo_root, [sys.executable, "scripts/check_style.py"])
    assert result.returncode == 0, result.stdout + result.stderr


def test_style_gate_catches_non_ascii(tmp_path, repo_root):
    # built from its code point so this file stays ascii and passes its own gate
    em_dash = chr(0x2014)
    (tmp_path / "bad.md").write_text(f"A line with an em dash {em_dash} in it.\n")
    result = run(repo_root, [sys.executable, "scripts/check_style.py",
                             "--root", str(tmp_path), "--quiet"])
    assert result.returncode == 1
    assert "non-ascii" in result.stderr


def test_style_gate_catches_wrapped_paragraphs(tmp_path, repo_root):
    (tmp_path / "bad.md").write_text(
        "This paragraph was wrapped to fit a column\nwidth, which is not allowed.\n")
    result = run(repo_root, [sys.executable, "scripts/check_style.py",
                             "--root", str(tmp_path), "--quiet"])
    assert result.returncode == 1
    assert "wrapped paragraph" in result.stderr


def test_library_imports_without_cuda():
    """Nothing at import time may require a GPU."""
    import llmperf
    from llmperf import (artifacts, kvcache, online_softmax, profile_schema,
                         roofline, shapes, timing, tolerance)
    assert llmperf.__version__


@pytest.mark.cuda
def test_extension_loads_when_cuda_is_present():
    """Skipped on this Mac; the first real run of this is on the pod."""
    from llmperf.bench import kernel_runner
    ext = kernel_runner.load_extension()
    assert set(ext.versions()) >= set(kernel_runner.VERSIONS)
