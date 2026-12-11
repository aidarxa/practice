#!/usr/bin/env python3
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import resident
import run


class ResidentTests(unittest.TestCase):
    def test_exact_metadata_is_required(self):
        wanted = {"table": dict(rows=17, columns=3)}
        resident.verify_tables([dict(table_name="table", rows="17", columns=3)], wanted)
        for rows in ([dict(table_name="table", rows=16, columns=3)],
                     [dict(table_name="table", rows=17, columns=2)],
                     [dict(table_name="table", rows=17, columns=3)] * 2):
            with self.assertRaises(RuntimeError):
                resident.verify_tables(rows, wanted)

    def test_swap_is_reported_not_disabled_or_rejected(self):
        self.assertTrue(resident.verify_swap(dict(pswpin=7, pswpout=9), dict(pswpin=7, pswpout=9)))
        self.assertFalse(resident.verify_swap(dict(pswpin=7, pswpout=9), dict(pswpin=8, pswpout=9)))

    def test_clickhouse_copies_all_tables_without_target_sql_or_eviction(self):
        star = resident.clickhouse_setup("star")
        self.assertEqual(star.count("INSERT INTO"), 5)
        self.assertEqual(star.count("ENGINE=Memory SETTINGS compress=1"), 5)
        self.assertNotIn("max_rows_to_keep", star)
        self.assertNotIn("GROUP BY", star)
        flat = resident.clickhouse_setup("flat")
        self.assertEqual(flat.count("INSERT INTO"), 1)
        self.assertIn("SELECT * FROM ssb_sf10_flat.lineorder_flat", flat)

    def test_duckdb_full_bounded_copy_checkpoint_then_detach_before_timer(self):
        with tempfile.TemporaryDirectory() as name:
            data = Path(name)
            (data / "completion.json").write_text(json.dumps(dict(row_counts=dict(lineorder=2_000_017))))
            (data / "schema.json").write_text(json.dumps(dict(flat_columns=[{}, {}])))
            text = resident.duckdb_input("flat", data, data, 20_000_000_000, 12)
            self.assertEqual(text.count("INSERT INTO"), 3)
            self.assertIn("rowid>=2000000 AND rowid<2000017", text)
            self.assertEqual(text.count("FORCE CHECKPOINT"), 3)
            self.assertLess(text.index("DETACH source"), text.index("resident-ready.json"))
            self.assertNotIn(".timer on", text)
            self.assertNotIn("swapoff", text)
            self.assertIn('.shell "cat /proc/$PPID/status >', text)

    def test_dot_shell_uses_one_command_argument_for_redirection(self):
        text = resident.shell_line("cat /proc/$PPID/status > '/a path/ready.status'")
        self.assertTrue(text.startswith('.shell "'))
        self.assertEqual(json.loads(text.removeprefix(".shell ")),
                         "cat /proc/$PPID/status > '/a path/ready.status'")

    def test_checkpoint_cadence_keeps_copy_ranges_and_checkpoints_the_tail(self):
        with tempfile.TemporaryDirectory() as name:
            data = Path(name)
            (data / "completion.json").write_text(json.dumps(dict(row_counts=dict(lineorder=12_000_017))))
            (data / "schema.json").write_text(json.dumps(dict(flat_columns=[{}, {}])))
            original = resident.duckdb_input("flat", data, data, 20_000_000_000, 12)
            deferred = resident.duckdb_input("flat", data, data, 20_000_000_000, 12, 5)
            copies = lambda text: [line for line in text.splitlines() if line.startswith("INSERT INTO")]
            self.assertEqual(copies(original), copies(deferred))
            self.assertEqual(original.count("FORCE CHECKPOINT"), 13)
            self.assertEqual(deferred.count("FORCE CHECKPOINT"), 3)
            for value in (0, -1, 11, 1.5):
                with self.assertRaises(ValueError):
                    resident.duckdb_input("flat", data, data, 20_000_000_000, 12, value)


class CompactEvidenceTests(unittest.TestCase):
    def fixture(self, root):
        directory = root / "process"
        directory.mkdir()
        prefix = run.PREFIX
        text = ""
        for index in range(4):
            text += f"{prefix}{index}__\nvalue\n17\nRun Time (s): real 0.001 user 0.000100 sys 0.000000\n"
        text += f"{prefix}4__\n"
        (directory / "stdout.log").write_text(text)
        (directory / "stderr.log").write_text("")
        case = dict(id="toy--s0", query_id="toy", statement_index=0, class_id="toy", result_types=["integer"])
        info = dict(directory="process", engine="duckdb", variant="star", index=0, tag="toy",
                    timed_out=False, resident_ready=True,
                    items=[dict(case=case, phase="cold" if n == 0 else f"hot{n}", trial=n) for n in range(4)])
        return directory, info

    def test_one_full_answer_all_native_times_no_duplicate_payload(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            directory, info = self.fixture(root)
            with patch.object(run, "no_engines"):
                result = run.compact_instance(root, info)
            self.assertEqual(result["answers_verified"], 1)
            self.assertFalse((directory / "stdout.log").exists())
            self.assertFalse((directory / "stdout.log.gz").exists())
            records = json.loads((directory / "records.json").read_text())
            self.assertEqual([row["native_seconds"] for row in records], ["0.001"] * 4)
            self.assertEqual([row["row_count"] for row in records], [1] * 4)
            answers = list((root / "answers").rglob("*.gz"))
            self.assertEqual(len(answers), 1)
            self.assertEqual(gzip.decompress(answers[0].read_bytes()), b"value\n17\n")

    def test_failed_answer_roundtrip_preserves_raw_duplicate_log(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            directory, info = self.fixture(root)
            original = (directory / "stdout.log").read_bytes()
            real = run.gzip.open

            def faulty(path, mode="rb", *args, **kwargs):
                if mode == "rb":
                    raise OSError("injected roundtrip failure")
                return real(path, mode, *args, **kwargs)

            with patch.object(run, "no_engines"), patch.object(run.gzip, "open", side_effect=faulty):
                with self.assertRaises(OSError):
                    run.compact_instance(root, info)
            self.assertEqual((directory / "stdout.log").read_bytes(), original)
            self.assertFalse((directory / "records.json").exists())


if __name__ == "__main__":
    unittest.main()
