#!/usr/bin/env python3
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


class ClientOutputTimerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        destination = os.environ.get("CLIENT_OUTPUT_TEST_ARTIFACTS")
        cls.root = Path(tempfile.mkdtemp(prefix="native-client-output-", dir=destination))
        cls.timer, cls.fixture = cls.root / "timer", cls.root / "fixture"
        for source, target in [
            (ROOT / "olap_bench/tools/client_output_timer.cpp", cls.timer),
            (Path(__file__).with_name("client_output_fixture.cpp"), cls.fixture),
        ]:
            argv = ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                    str(source), "-o", str(target), "-lutil", "-pthread"]
            result = subprocess.run(argv, capture_output=True, text=True)
            target.with_suffix(".build.stdout").write_text(result.stdout)
            target.with_suffix(".build.stderr").write_text(result.stderr)
            target.with_suffix(".build.argv.json").write_text(json.dumps(argv))
            if result.returncode:
                raise RuntimeError(result.stderr)

    @classmethod
    def tearDownClass(cls):
        if not os.environ.get("CLIENT_OUTPUT_TEST_ARTIFACTS"):
            shutil.rmtree(cls.root)

    def observe(self, sqls, mode="normal", timeout=3000, metric=None):
        directory = Path(tempfile.mkdtemp(prefix=self._testMethodName + "-", dir=self.root))
        marker = "__FIXTURE_CLIENT_READY_095fb9__ "
        (directory / "marker").write_text(marker)
        plan = []
        for index, sql in enumerate(sqls):
            source = directory / f"{index}.sql"
            source.write_text(sql + "\n")
            plan.append(f"{index}\t{timeout}\t{source}\n")
        (directory / "plan.tsv").write_text("".join(plan))
        argv = [str(self.timer), "--out", str(directory), "--plan", str(directory / "plan.tsv"),
                "--marker", str(directory / "marker")]
        if metric is not None:
            argv += ["--metric", metric]
        argv += ["--", str(self.fixture), marker, mode]
        result = subprocess.run(argv, capture_output=True, text=True, timeout=15)
        (directory / "observer.stdout").write_text(result.stdout)
        (directory / "observer.stderr").write_text(result.stderr)
        (directory / "observer.argv.json").write_text(json.dumps(argv))
        events_path = directory / "client-events.jsonl"
        events = [json.loads(line) for line in events_path.read_text().splitlines()] if events_path.exists() else []
        return directory, result, events

    def test_startup_is_outside_query_interval(self):
        _, result, events = self.observe(["small;"], "startup")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertGreaterEqual(events[0]["client_ready_ms"], 390)
        self.assertLess(events[1]["client_full_output_ms"], 300)

    def test_waits_for_last_portion_and_writes_it_before_end(self):
        directory, result, events = self.observe(["slow;"])
        self.assertEqual(result.returncode, 0, result.stderr)
        event = events[1]
        self.assertGreaterEqual(event["client_full_output_ms"], 140)
        data = (directory / event["response_file"]).read_bytes()
        self.assertIn(b"LAST-SLOW-ROW\n", data)
        self.assertEqual(event["output_bytes"], len(data))

    def test_streams_more_than_pipe_capacity_without_truncation(self):
        directory, result, events = self.observe(["large;"])
        self.assertEqual(result.returncode, 0, result.stderr)
        data = (directory / events[1]["response_file"]).read_bytes()
        self.assertEqual(data.count(b"x"), 64 * 65536)
        self.assertIn(b"LAST-LARGE-ROW\n", data)
        self.assertEqual(len(data), events[1]["output_bytes"])

    def test_four_requests_keep_one_client_and_order(self):
        directory, result, events = self.observe(["small;"] * 4)
        self.assertEqual(result.returncode, 0, result.stderr)
        for index, event in enumerate(events[1:]):
            data = (directory / event["response_file"]).read_text()
            self.assertIn(f"PID:{events[0]['client_pid']} COUNT:{index + 1}", data)
            self.assertTrue(event["complete"])
            if index:
                self.assertGreaterEqual(event["begin_ns"], events[index]["end_ns"])

    def test_recognizes_marker_split_between_reads(self):
        _, result, events = self.observe(["small;"], "split")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(events[1]["complete"])

    def test_query_error_keeps_raw_response_not_an_oracle_pass(self):
        directory, result, events = self.observe(["error;", "small;"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(b"QUERY_ERROR", (directory / "response-0.raw").read_bytes())
        self.assertNotIn("outcome", events[1])
        self.assertNotIn("oracle", json.dumps(events))

    def test_abort_does_not_execute_tail(self):
        _, result, events = self.observe(["abort;", "small;"])
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(events), 2)
        self.assertFalse(events[1]["complete"])
        self.assertIsNone(events[1]["client_full_output_ms"])

    def test_timeout_does_not_turn_partial_output_into_success(self):
        _, result, events = self.observe(["hang;", "small;"], timeout=100)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(events[1]["complete"])
        self.assertIn("deadline", events[1]["error"])
        self.assertEqual(len(events), 2)

    def test_display_metric_waits_for_requested_window_and_both_row_counts(self):
        directory, result, events = self.observe(["preview;"], metric="client_display_ms")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(events[0]["metric"], "client_display_ms")
        self.assertIn("client_display_ms", events[1])
        self.assertNotIn("client_full_output_ms", events[1])
        raw = (directory / "response-0.raw").read_bytes()
        self.assertEqual(raw.count(b"0\n"), 1002)  # 1000 values and two count lines.
        self.assertIn(b"Rows returned: 60000000\nRows shown: 1000\n--- End ---\n", raw)

    def test_display_metric_timeout_is_not_full_output_measurement(self):
        _, result, events = self.observe(["hang;"], timeout=100, metric="client_display_ms")
        self.assertNotEqual(result.returncode, 0)
        self.assertIsNone(events[1]["client_display_ms"])
        self.assertNotIn("client_full_output_ms", events[1])

    def test_rejects_unknown_metric_before_starting_client(self):
        _, result, events = self.observe(["small;"], metric="untrusted-name")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Unsupported metric", result.stderr)
        self.assertEqual(events, [])


if __name__ == "__main__":
    unittest.main()
