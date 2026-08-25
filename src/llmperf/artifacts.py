"""Writing result artifacts.

Layout: results/<GPU model>/<route>/<run id>/profile.yaml, keyed by GPU
because a number without its hardware means nothing. Raw trials sit next to
the summary and are hashed into it, so a summary cannot drift from the
samples it came from.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import profile_schema

RESULTS_ROOT = Path("results")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def plain(value):
    """Convert library types to ones yaml can write.

    torch.__version__ and numpy scalars are subclasses of str, int and float.
    safe_dump refuses them, which would fail after a long measurement rather
    than before it, so every artifact is normalized on the way out.
    """
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, str):
        return str(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if hasattr(value, "item"):  # numpy and torch scalars
        return plain(value.item())
    return str(value)


def slug(text: str) -> str:
    """Filesystem-safe token, used for GPU names and run tags."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", text.strip())
    return cleaned.strip("-") or "unknown"


def git_info(repo_root: Path = Path(".")) -> dict:
    def run(args):
        try:
            out = subprocess.run(args, cwd=repo_root, capture_output=True,
                                 text=True, timeout=10)
            return out.stdout.strip() if out.returncode == 0 else ""
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return ""

    sha = run(["git", "rev-parse", "--short", "HEAD"]) or "nogit"
    dirty = bool(run(["git", "status", "--porcelain"]))
    return {"git_sha": sha, "git_dirty": dirty}


def run_id(tag: str, sha: str, stamp: str = "") -> str:
    """Sortable, unique, and traceable back to the exact commit."""
    stamp = stamp or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{sha}-{slug(tag)}"


def run_dir(gpu_name: str, route: str, rid: str, root: Path = RESULTS_ROOT) -> Path:
    return root / slug(gpu_name) / f"route_{route}" / rid


@dataclass
class Artifact:
    """One measurement, on its way to disk."""
    env: dict
    config: dict
    metrics: dict
    provenance: dict
    status: dict
    raw_trials: list = None

    def document(self) -> dict:
        return {"env": self.env, "config": self.config, "metrics": self.metrics,
                "provenance": self.provenance, "status": self.status}

    def write(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)

        if self.raw_trials is not None:
            payload = json.dumps({"trials": plain(self.raw_trials)}, indent=2,
                                 sort_keys=True)
            (directory / "raw_trials.json").write_text(payload)
            digest = hashlib.sha256(payload.encode()).hexdigest()
            self.provenance["raw_trials_sha256"] = digest

        self.provenance.setdefault("finished_utc", utc_now())
        doc = plain(self.document())
        profile_schema.validate(doc)

        import yaml
        path = directory / "profile.yaml"
        # write to a temp file first so an interrupted run cannot leave a
        # half-written artifact that later reads as valid
        tmp = directory / "profile.yaml.tmp"
        tmp.write_text(yaml.safe_dump(doc, sort_keys=False, default_flow_style=False))
        os.replace(tmp, path)
        return path


def new_provenance(repo_root: Path = Path(".")) -> dict:
    info = git_info(repo_root)
    return {"git_sha": info["git_sha"], "git_dirty": info["git_dirty"],
            "argv": list(sys.argv), "started_utc": utc_now()}


def load_all(results_root: Path, relative_to: Path = None) -> list:
    """Every committed profile.yaml, each tagged with the path it came from.

    The path travels with the document so a figure or a table can name the
    artifact behind every number it shows.
    """
    import yaml
    documents = []
    for path in sorted(Path(results_root).rglob("profile.yaml")):
        doc = yaml.safe_load(path.read_text())
        doc["_path"] = str(path.relative_to(relative_to) if relative_to else path)
        documents.append(doc)
    return documents


def read_metric(profile_path: Path, dotted: str):
    """Resolve `metrics.p50_ms` style paths, used by the traceability check."""
    import yaml
    doc = yaml.safe_load(profile_path.read_text())
    node = doc
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"{dotted} not found in {profile_path}")
        node = node[part]
    return node
