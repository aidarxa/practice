#!/usr/bin/env python3
import json
from pathlib import Path
import tempfile
import unittest

import continuation


class ContinuationTests(unittest.TestCase):
    def fixture(self, root):
        source = root / "source"
        source.mkdir()
        out = root / "series"
        out.mkdir()
        audit = out / "preload-continuation-v2"
        audit.mkdir()
        evidence = out / "old-stdin.sql"
        evidence.write_text("unchanged first SQL and its four native-timed repetitions\n")
        (out / "actions.jsonl").write_text('{"index":0}\n')
        (audit / "actions-before.jsonl").write_bytes((out / "actions.jsonl").read_bytes())
        snapshot = dict(completed_prefix=1, prefix_evidence_sha256={
            "old-stdin.sql": continuation.sha(evidence)})
        (audit / "pause-snapshot.json").write_text(json.dumps(snapshot))
        protected, overrides = {}, {}
        for name in ("run.py", "resident.py"):
            path = source / name
            path.write_text("original")
            original = continuation.sha(path)
            protected[str(path)] = original
            path.write_text("new preload dispatch")
            overrides[name] = dict(original_sha256=original, new_sha256=continuation.sha(path))
        protected["immutable-data-file"] = "untouched-data-digest"
        series = dict(protected_sha256=protected)
        (out / "series.json").write_text(json.dumps(series))
        (source / "continuation.py").write_text("audited helper")
        policy = dict(version=continuation.VERSION, series_directory=str(out), engine="duckdb", variant="flat",
                      checkpoint_batches=5, completed_prefix=1, source_overrides=overrides,
                      additional_sources={"continuation.py": continuation.sha(source / "continuation.py")},
                      frozen_series_sha256=continuation.sha(out / "series.json"),
                      pause_snapshot_sha256=continuation.sha(audit / "pause-snapshot.json"))
        path = audit / "policy.json"
        path.write_text(json.dumps(policy))
        return out, source, series, path, policy

    def test_only_future_duckdb_flat_gets_new_cadence(self):
        with tempfile.TemporaryDirectory() as name:
            out, source, series, path, policy = self.fixture(Path(name))
            loaded, hashes = continuation.load(out, series, source, path)
            self.assertEqual(loaded, policy)
            self.assertEqual(hashes["immutable-data-file"], series["protected_sha256"]["immutable-data-file"])
            self.assertEqual(hashes[str(source / "run.py")], continuation.sha(source / "run.py"))
            self.assertEqual(continuation.cadence(loaded, 0, "clickhouse", "star"), 1)
            self.assertEqual(continuation.cadence(loaded, 1, "duckdb", "flat"), 5)
            with self.assertRaises(ValueError):
                continuation.cadence(loaded, 1, "duckdb", "star")

    def test_modified_completed_input_is_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            out, source, series, path, policy = self.fixture(Path(name))
            (out / "old-stdin.sql").write_text("changed")
            with self.assertRaises(ValueError):
                continuation.load(out, series, source, path)

    def test_unrelated_source_override_and_wrong_original_hash_are_rejected(self):
        for mutation in ("extra-file", "wrong-original"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as name:
                out, source, series, path, policy = self.fixture(Path(name))
                if mutation == "extra-file":
                    policy["source_overrides"]["workload.py"] = {}
                else:
                    policy["source_overrides"]["run.py"]["original_sha256"] = "wrong"
                path.write_text(json.dumps(policy))
                with self.assertRaises(ValueError):
                    continuation.load(out, series, source, path)

    def test_changed_pause_snapshot_or_ledger_is_rejected(self):
        for mutation in ("snapshot", "ledger"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as name:
                out, source, series, path, policy = self.fixture(Path(name))
                target = path.with_name("pause-snapshot.json") if mutation == "snapshot" else out / "actions.jsonl"
                target.write_text("{}\n")
                with self.assertRaises(ValueError):
                    continuation.load(out, series, source, path)


if __name__ == "__main__":
    unittest.main()
