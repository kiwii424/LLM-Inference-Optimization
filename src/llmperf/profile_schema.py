"""Schema for a result artifact.

One profile.yaml per run, with four blocks: where it ran, what was run, what
came out, and how to get back to the exact code. A number that cannot be
traced to one of these files does not go in the README.
"""

from typing import Any

SCHEMA: dict = {
    "type": "object",
    "required": ["env", "config", "metrics", "provenance", "status"],
    "additionalProperties": False,
    "properties": {
        "env": {
            "type": "object",
            "required": ["gpu_name", "torch", "python"],
            "properties": {
                "gpu_name": {"type": "string"},
                "compute_capability": {"type": "string"},
                "vram_total_gb": {"type": "number"},
                "driver": {"type": "string"},
                "cuda_runtime": {"type": ["string", "null"]},
                "torch": {"type": ["string", "null"]},
                "python": {"type": "string"},
                "platform": {"type": "string"},
                "hostname": {"type": "string"},
                "container_image": {"type": "string"},
                "ncu_available": {"type": ["string", "boolean"]},
                "multiprocessors": {"type": "integer"},
                "lockfile": {"type": "string"},
                "library_versions": {"type": "object"},
                "clocks_before": {"type": "object"},
                "clocks_after": {"type": "object"},
                "clock_lock": {"type": "object"},
                "thermally_suspect": {"type": "boolean"},
                "thermal_reasons": {"type": "array", "items": {"type": "string"}},
            },
        },
        "config": {
            "type": "object",
            "required": ["route", "rung"],
            "properties": {
                "route": {"type": "string", "enum": ["a", "b"]},
                "rung": {"type": "string"},
                "seed": {"type": "integer"},
                "shape": {"type": "object"},
                "model": {"type": "string"},
                "quantization": {"type": "string"},
                "stack": {"type": "string", "enum": ["hf", "vllm", "none"]},
                "batch_size": {"type": "integer"},
                "seq_len": {"type": "integer"},
                "max_new_tokens": {"type": "integer"},
                "warmup": {"type": "integer"},
                "trials": {"type": "integer"},
                "prompt_template_hash": {"type": "string"},
                "dataset_split_hash": {"type": "string"},
                "extra": {"type": "object"},
            },
        },
        "metrics": {"type": "object"},
        "provenance": {
            "type": "object",
            "required": ["git_sha", "argv", "started_utc"],
            "properties": {
                "git_sha": {"type": "string"},
                "git_dirty": {"type": "boolean"},
                "argv": {"type": "array", "items": {"type": "string"}},
                "started_utc": {"type": "string"},
                "finished_utc": {"type": "string"},
                "raw_trials_sha256": {"type": "string"},
            },
        },
        "status": {
            "type": "object",
            "required": ["state"],
            "properties": {
                "state": {"type": "string", "enum": ["ok", "degraded", "failed"]},
                "reasons": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
}


def validate(document: dict) -> None:
    """Raise if the artifact does not match the schema or holds a NaN."""
    import jsonschema
    jsonschema.validate(document, SCHEMA)
    _reject_nan(document.get("metrics", {}), "metrics")


def _reject_nan(node: Any, path: str) -> None:
    """A NaN metric means a failed run recorded as a successful one."""
    if isinstance(node, dict):
        for key, value in node.items():
            _reject_nan(value, f"{path}.{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            _reject_nan(value, f"{path}[{i}]")
    elif isinstance(node, float):
        if node != node or node in (float("inf"), float("-inf")):
            raise ValueError(f"non-finite metric at {path}: {node}")
