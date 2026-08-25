"""Artifact writing, schema validation, and the traceability rule."""

import json

import pytest

from llmperf import artifacts, profile_schema


def minimal_document():
    return {
        "env": {"gpu_name": "NVIDIA GeForce RTX 4090", "torch": "2.5.0",
                "python": "3.11.9"},
        "config": {"route": "a", "rung": "attn_v3"},
        "metrics": {"p50_ms": 1.25},
        "provenance": {"git_sha": "abc1234", "argv": ["x"],
                       "started_utc": "2026-08-12T00:00:00Z"},
        "status": {"state": "ok"},
    }


def test_valid_document_passes():
    profile_schema.validate(minimal_document())


def test_missing_env_field_is_rejected():
    doc = minimal_document()
    del doc["env"]["gpu_name"]
    with pytest.raises(Exception):
        profile_schema.validate(doc)


def test_missing_block_is_rejected():
    doc = minimal_document()
    del doc["provenance"]
    with pytest.raises(Exception):
        profile_schema.validate(doc)


def test_nan_metric_is_rejected():
    """A NaN means a failed run being recorded as a successful one."""
    doc = minimal_document()
    doc["metrics"]["p50_ms"] = float("nan")
    with pytest.raises(ValueError):
        profile_schema.validate(doc)


def test_infinite_metric_is_rejected():
    doc = minimal_document()
    doc["metrics"]["nested"] = {"value": float("inf")}
    with pytest.raises(ValueError):
        profile_schema.validate(doc)


def test_unknown_state_is_rejected():
    doc = minimal_document()
    doc["status"]["state"] = "probably fine"
    with pytest.raises(Exception):
        profile_schema.validate(doc)


def test_run_directory_is_keyed_by_gpu(tmp_path):
    path = artifacts.run_dir("NVIDIA GeForce RTX 4090", "a", "20260812-000000-abc-v3",
                             root=tmp_path)
    assert "NVIDIA-GeForce-RTX-4090" in str(path)
    assert path.parent.name == "route_a"


def test_slug_makes_names_filesystem_safe():
    assert artifacts.slug("NVIDIA A100-SXM4 80GB") == "NVIDIA-A100-SXM4-80GB"
    assert artifacts.slug("") == "unknown"


def test_write_produces_a_readable_artifact(tmp_path):
    doc = minimal_document()
    artifact = artifacts.Artifact(env=doc["env"], config=doc["config"],
                                  metrics=doc["metrics"],
                                  provenance=doc["provenance"],
                                  status=doc["status"],
                                  raw_trials=[1.2, 1.3, 1.25])
    path = artifact.write(tmp_path / "run")
    assert path.exists()

    value = artifacts.read_metric(path, "metrics.p50_ms")
    assert value == pytest.approx(1.25)

    trials = json.loads((tmp_path / "run" / "raw_trials.json").read_text())
    assert trials["trials"] == [1.2, 1.3, 1.25]


def test_raw_trials_are_hashed_into_the_summary(tmp_path):
    """The summary cannot drift from the samples it came from."""
    doc = minimal_document()
    artifact = artifacts.Artifact(env=doc["env"], config=doc["config"],
                                  metrics=doc["metrics"],
                                  provenance=doc["provenance"],
                                  status=doc["status"], raw_trials=[1.0, 2.0])
    path = artifact.write(tmp_path / "run")
    digest = artifacts.read_metric(path, "provenance.raw_trials_sha256")
    assert len(digest) == 64


def test_no_temp_file_is_left_behind(tmp_path):
    doc = minimal_document()
    artifacts.Artifact(env=doc["env"], config=doc["config"],
                       metrics=doc["metrics"], provenance=doc["provenance"],
                       status=doc["status"]).write(tmp_path / "run")
    assert not (tmp_path / "run" / "profile.yaml.tmp").exists()


def test_read_metric_reports_a_missing_key(tmp_path):
    doc = minimal_document()
    path = artifacts.Artifact(env=doc["env"], config=doc["config"],
                              metrics=doc["metrics"],
                              provenance=doc["provenance"],
                              status=doc["status"]).write(tmp_path / "run")
    with pytest.raises(KeyError):
        artifacts.read_metric(path, "metrics.nonexistent")
