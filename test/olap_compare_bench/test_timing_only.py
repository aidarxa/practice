#!/usr/bin/env python3
from contextlib import ExitStack, redirect_stdout
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import analyze
import export
import run
import timing_only


class TimingOnlyTests(unittest.TestCase):
    def fixture(self, out, all_configs=False):
        configs = []
        selections = export.CONFIGS if all_configs else (("duckdb", "star"),)
        queries = list(analyze.GROUPS) if all_configs else ["q11"]
        index = 0
        for engine, variant in selections:
            cases = [dict(id=query + "--s0", query_id=query) for query in queries]
            configs.append(dict(engine=engine, variant=variant, cases=cases))
            schedules = [
                ("isolated-" + case["id"], [(case, phase) for phase in ("cold", "hot1", "hot2", "hot3")])
                for case in cases]
            schedules.append(("long-session", [(case, "session-first") for case in cases]))
            for tag, items in schedules:
                directory = out / engine / variant / tag
                directory.mkdir(parents=True)
                process = dict(index=index, engine=engine, variant=variant, tag=tag, swap_observed=False,
                               stdout_compaction=dict(raw_bytes=100), directory=str(directory.relative_to(out)))
                (directory / "process.json").write_text(json.dumps(process))
                records = [dict(
                    engine=engine, variant=variant, id=case["id"], query_id=case["query_id"],
                    statement_index=0, phase=phase, temperature_status=phase, position=position,
                    process=index, outcome="executed", timing_ms=17.0, native_seconds="0.017",
                    native_unit="s", native_metric="native test timer", row_count=1,
                    resident_ready=True, deadline_fired=False)
                    for position, (case, phase) in enumerate(items, 1)]
                (directory / "records.json").write_text(json.dumps(records))
                index += 1
            answer = out / "answers" / engine / variant / "q11--s0.csv.gz"
            answer.parent.mkdir(parents=True)
            answer.write_bytes(b"Invalid gzip: payload must never be opened by timing-only export.")
        series = dict(configs=configs, instances=index, attempts=len(selections) * len(queries) * 5,
                      prepared_utc="unit-test", threads=12, memory_bytes=20_000_000_000,
                      wsl_memory_bytes=25_200_513_024, resident_profiles=dict(profile="unit-test"),
                      timing="native timer", watchdog="native safety guard",
                      excluded_flat={}, protected_sha256={})
        complete = dict(instances=index, finished_utc="unit-test", input_mismatches=[])
        policy = dict(skip_result_validation=True, series_directory=str(out), user_request="Skip repeat validation")
        for name, value in (("series.json", series), ("collection-complete.json", complete),
                            ("validation-policy.json", policy)):
            (out / name).write_text(json.dumps(value))

    def forbid_validation(self, stack):
        stack.enter_context(patch.object(run, "no_engines"))
        for name in ("ssb_check", "compare_answers", "canonical_file", "parsed_rows"):
            stack.enter_context(patch.object(analyze, name, side_effect=AssertionError("Result validation forbidden")))
        stack.enter_context(patch.object(analyze.gzip, "open", side_effect=AssertionError("Payload read forbidden")))
        stack.enter_context(patch.object(analyze.subprocess, "run", side_effect=AssertionError("External checker forbidden")))
        stack.enter_context(patch.object(analyze.subprocess, "Popen", side_effect=AssertionError("External checker forbidden")))

    def test_metadata_only_preserves_times_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as name, ExitStack() as stack:
            out = Path(name)
            self.fixture(out)
            self.forbid_validation(stack)
            summary = timing_only.prepare_summary(out)
            self.assertEqual(summary["attempts"], 5)
            self.assertEqual(summary["ssb"], {"skipped-user-request": 5})
            row = summary["table"][0]
            self.assertEqual(row["cold_ms"], 17)
            self.assertEqual(row["hot_median_ms"], 17)
            self.assertEqual(row["session_first_ms"], 17)
            self.assertEqual(row["independent_correctness"], "skipped-user-request")
            self.assertEqual(row["cross_engine_correctness"], "skipped-user-request")
            self.assertEqual(timing_only.prepare_summary(out), summary)

    def test_waiver_must_be_explicit_and_belong_to_this_series(self):
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            self.fixture(out)
            for policy in (dict(skip_result_validation=False, series_directory=str(out)),
                           dict(skip_result_validation=True, series_directory="another-series")):
                (out / "validation-policy.json").write_text(json.dumps(policy))
                with self.assertRaises(ValueError):
                    timing_only.prepare_summary(out)
            self.assertFalse((out / "analysis").exists())

    def test_queued_old_analyzer_uses_the_waiver_before_any_oracle(self):
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            (out / "validation-policy.json").write_text(json.dumps(dict(skip_result_validation=True)))
            with patch.object(sys, "argv", ["analyze.py", "--out", str(out)]), \
                    patch.object(timing_only, "prepare_summary") as native_only, redirect_stdout(io.StringIO()):
                analyze.main()
            native_only.assert_called_once_with(out.resolve())
            self.assertFalse((out / "analysis").exists())

    def test_final_report_and_csv_need_no_payload_or_checker(self):
        with tempfile.TemporaryDirectory() as name, ExitStack() as stack:
            root = Path(name)
            out = root / "series"
            out.mkdir()
            self.fixture(out, all_configs=True)
            source = root / "source"
            source.mkdir()
            (source / "source-revision.txt").write_text("unit-test\n")
            publish = root / "publish"
            self.forbid_validation(stack)
            stack.enter_context(patch.object(run, "ROOT", source))
            stack.enter_context(patch.object(sys, "argv", ["export.py", "--out", str(out), "--publish", str(publish)]))
            with redirect_stdout(io.StringIO()):
                export.main()
            evidence = publish / "evidence"
            self.assertFalse((evidence / "comparisons.json").exists())
            self.assertFalse((evidence / "projection-checks.json").exists())
            with (evidence / "long_session.csv").open(newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 52)
            with (evidence / "summary.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 52)
            self.assertTrue(all(row["cross_engine_correctness"] == "skipped-user-request" for row in rows))
            self.assertIn("Новые ответы не сравнивались", (publish / "REPORT.md").read_text())
            baseline = json.loads((evidence / "baseline.json").read_text())
            self.assertEqual(baseline["result_validation"]["status"], "skipped-user-request")


if __name__ == "__main__":
    unittest.main()
