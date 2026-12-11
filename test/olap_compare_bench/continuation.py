#!/usr/bin/env python3
"""Narrow, audited preload amendment; frozen SQL/data and completed evidence stay immutable."""
import hashlib
import json
from pathlib import Path


VERSION = "preload-cadence-continuation-v1"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(out, series, source, path):
    if path is None:
        return None, dict(series["protected_sha256"])
    policy = json.loads(path.read_text())
    if policy.get("version") != VERSION or policy.get("series_directory") != str(out):
        raise ValueError("Preload continuation belongs to another series/version")
    if policy.get("engine") != "duckdb" or policy.get("variant") != "flat":
        raise ValueError("This amendment is limited to the remaining DuckDB flat instances")
    if sha(out / "series.json") != policy.get("frozen_series_sha256"):
        raise ValueError("Frozen SQL/configuration manifest changed")
    cadence = policy.get("checkpoint_batches")
    if not isinstance(cadence, int) or not 2 <= cadence <= 10:
        raise ValueError("Unapproved checkpoint cadence")
    overrides = policy.get("source_overrides", {})
    if set(overrides) != {"run.py", "resident.py"}:
        raise ValueError("Only runner dispatch and preload implementation may be amended")
    expected = dict(series["protected_sha256"])
    for name, hashes in overrides.items():
        target = str(source / name)
        if expected.get(target) != hashes.get("original_sha256"):
            raise ValueError("Amendment does not name the original protected source")
        expected[target] = hashes["new_sha256"]
    if set(policy.get("additional_sources", {})) != {"continuation.py"}:
        raise ValueError("Missing or unexpected continuation helper")
    expected[str(source / "continuation.py")] = policy["additional_sources"]["continuation.py"]
    snapshot = out / "preload-continuation-v2/pause-snapshot.json"
    if sha(snapshot) != policy.get("pause_snapshot_sha256"):
        raise ValueError("Paused evidence snapshot changed")
    frozen = json.loads(snapshot.read_text())
    prefix = frozen["completed_prefix"]
    if policy.get("completed_prefix") != prefix:
        raise ValueError("Continuation prefix differs from the clean pause boundary")
    lines = (out / "actions.jsonl").read_bytes().splitlines(keepends=True)
    if len(lines) < prefix:
        raise ValueError("Completed instance prefix was shortened")
    original = out / "preload-continuation-v2/actions-before.jsonl"
    if b"".join(lines[:prefix]) != original.read_bytes():
        raise ValueError("Completed instance ledger changed")
    verify_evidence(out, policy)
    return policy, expected


def verify_evidence(out, policy):
    if policy is None:
        return
    if sha(out / "series.json") != policy.get("frozen_series_sha256"):
        raise ValueError("Frozen SQL/configuration manifest changed")
    path = out / "preload-continuation-v2/pause-snapshot.json"
    if sha(path) != policy.get("pause_snapshot_sha256"):
        raise ValueError("Paused evidence snapshot changed")
    snapshot = json.loads(path.read_text())
    for name, expected in snapshot["prefix_evidence_sha256"].items():
        target = (out / name).resolve()
        if not target.is_relative_to(out) or sha(target) != expected:
            raise ValueError("Completed input/metadata changed: " + name)


def cadence(policy, index, engine, variant):
    if policy is None or index < policy["completed_prefix"]:
        return 1
    if (engine, variant) != (policy["engine"], policy["variant"]):
        raise ValueError("Preload amendment would affect another configuration")
    return policy["checkpoint_batches"]


def profile(engine, checkpoint_batches=1):
    if engine == "clickhouse":
        return "clickhouse-memory-compress-v1"
    version = 1 if checkpoint_batches == 1 else 2
    return f"duckdb-inmemory-copy1m-checkpoint-every-{checkpoint_batches}-v{version}"
