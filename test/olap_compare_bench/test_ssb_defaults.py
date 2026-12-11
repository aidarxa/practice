#!/usr/bin/env python3
import json
from pathlib import Path
import tempfile
import unittest

import run
import ssb_defaults as diagnostic


class DefaultsDiagnosticTests(unittest.TestCase):
    def test_client_does_not_override_resource_or_cache_settings(self):
        command = diagnostic.client()
        self.assertIn("9000", command)
        self.assertIn("ssb_sf10", command)
        for forbidden in ("max_threads", "max_memory_usage", "use_query_cache", "join_algorithm"):
            self.assertFalse(any(forbidden in word for word in command))

    def test_native_command_has_bash_timer_and_no_python_proxy(self):
        command = diagnostic.native_command(Path("/results"), diagnostic.client())
        self.assertEqual(command[0], "bash")
        self.assertIn('time "$@"', command[2])
        self.assertNotIn("python3", command)
        self.assertIn("/results/process.time", command)
        self.assertIn("/results/stderr.log", command)

    def test_metadata_records_native_times_and_cache_misses_without_payload(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            (directory / "stderr.log").write_text("0.145\n0.100\n0.110\n0.120\n")
            events = [dict(query=f"/* {run.PREFIX}{i}__ */ SELECT value FROM table",
                           type="QueryFinish", exception_code=0, query_duration_ms=ms,
                           result_rows=7, query_cache_usage="None")
                      for i, ms in enumerate((146, 101, 111, 121))]
            (directory / "query-log.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
            result = diagnostic.records(directory, {"query_id": "q11"}, False)
            self.assertEqual([r["timing_ms"] for r in result], [145, 100, 110, 120])
            self.assertTrue(all(r["outcome"] == "executed" for r in result))
            self.assertTrue(all(r["independent_correctness"] == "skipped-user-request" for r in result))
            self.assertFalse((directory / "stdout.log").exists())

    def test_missing_native_timer_or_server_event_never_means_success(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            (directory / "stderr.log").write_text("")
            event = dict(query=f"/* {run.PREFIX}0__ */ SELECT value FROM table",
                         type="QueryFinish", exception_code=0, query_duration_ms=12,
                         result_rows=1, query_cache_usage="None")
            (directory / "query-log.jsonl").write_text(json.dumps(event) + "\n")
            result = diagnostic.records(directory, {"query_id": "q11"}, False)
            self.assertEqual(result[0]["outcome"], "missing-native-timer")
            self.assertEqual(result[1]["outcome"], "not-executed")
            self.assertEqual(result[1]["temperature_status"], "repeat-after-error")

    def test_existing_directory_is_never_replayed(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as name, patch.object(run, "no_engines"):
            with self.assertRaises(FileExistsError):
                diagnostic.collect(Path(name))

    def test_saves_one_complete_native_answer_without_cell_conversion(self):
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            (out / "answers").mkdir()
            directory = out / "q11"
            directory.mkdir()
            text = b"".join(
                f"/* {run.PREFIX}{i}__ */\nSELECT value;\n\nvalue\n  exact Text  \n".encode()
                for i in range(4))
            (directory / "stdout.log").write_bytes(text)
            diagnostic.save_answer(directory, out, {"query_id": "q11"},
                                   [dict(outcome="executed")] * 4)
            self.assertEqual((out / "answers/q11.tsv").read_bytes(), b"value\n  exact Text  \n")


if __name__ == "__main__":
    unittest.main()
