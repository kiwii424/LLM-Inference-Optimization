"""Shared CLI plumbing: arguments, dry-run printing, artifact assembly."""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from llmperf import artifacts, gpuinfo  # noqa: E402


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dry-run", action="store_true",
                        help="print what would run and exit")
    parser.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--tag", default="")
    return parser


def announce(rung: str, plan: list) -> None:
    print(f"[{rung}]")
    for line in plan:
        print(f"  {line}")


def write_artifact(*, route: str, rung: str, config: dict, metrics: dict,
                   raw_trials=None, results_root="results",
                   status=None, extra_env=None) -> Path:
    """Assemble and write one profile.yaml, with the environment captured here."""
    env = gpuinfo.device_block()
    if extra_env:
        env.update(extra_env)

    provenance = artifacts.new_provenance(REPO_ROOT)
    rid = artifacts.run_id(rung, provenance["git_sha"])
    directory = artifacts.run_dir(env.get("gpu_name", "no-gpu"), route, rid,
                                  root=Path(results_root))

    artifact = artifacts.Artifact(
        env=env, config=config, metrics=metrics, provenance=provenance,
        status=status or {"state": "ok"}, raw_trials=raw_trials,
    )
    path = artifact.write(directory)
    print(f"wrote {path}")
    return path


def lock_clocks_once(index: int = 0) -> dict:
    """Pin the SM clock for the session, if the pod allows it.

    Shared pods usually refuse. The outcome is recorded rather than assumed,
    because an unlocked clock widens every distribution measured after it.
    """
    outcome = gpuinfo.try_lock_clocks(index)
    if not outcome.get("locked"):
        print(f"clocks not locked: {outcome.get('detail', 'unknown')}")
    return outcome


def with_clock_samples(fn, index: int = 0):
    """Run fn between two clock readings and attach the thermal verdict."""
    before = gpuinfo.sample_clocks(index)
    result = fn()
    after = gpuinfo.sample_clocks(index)
    verdict = gpuinfo.thermal_verdict(before, after)
    env = {"clocks_before": before, "clocks_after": after,
           "thermally_suspect": verdict["thermally_suspect"],
           "thermal_reasons": verdict["reasons"]}
    return result, env
