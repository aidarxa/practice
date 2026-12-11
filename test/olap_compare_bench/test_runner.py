#!/usr/bin/env python3
import json
from pathlib import Path
import gzip
import tempfile
import unittest
from unittest.mock import Mock, patch

import run
import workload


class WorkloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = {}
        import re
        header = (workload.ROOT / "include/storage/ssb_schema.h").read_text()
        for name, table in re.findall(r'\{"(\w+)", "(LINEORDER|CUSTOMER|SUPPLIER|PART|DDATE)", \d+,', header):
            cls.schema.setdefault(table.lower(), []).append({"name": name, "kind": "integer"})

    def test_schedule(self):
        cases = workload.cases()
        self.assertEqual(len(cases), 66)
        self.assertEqual([c["query_id"] for c in cases[:13]], [
            "q11", "q12", "q13", "q21", "q22", "q23", "q31", "q32", "q33", "q34", "q41", "q42", "q43"])
        self.assertEqual(len(list(workload.schedule(cases))), 67)
        self.assertEqual(sum(len(items) for _, items in workload.schedule(cases)), 330)
        flat = [c for c in cases if c["query_id"] not in workload.EXCLUDED]
        self.assertEqual(len(flat), 60)
        self.assertEqual(sum(len(items) for _, items in workload.schedule(flat)), 300)
        self.assertEqual([c["statement_index"] for c in cases if c["query_id"] == "three_valued_logic"], [0, 1, 2])

    def test_flat_preserves_width(self):
        cases = workload.cases()
        for name, width in [("proj_join_02_star_customer", 25), ("stress_02_wide_star_customer_supplier", 32)]:
            case = next(c for c in cases if c["query_id"] == name)
            sql = workload.flat_sql(case["sql"], self.schema)
            self.assertEqual(len(sql.split("FROM")[0].removeprefix("SELECT ").strip().split(",")), width)
            self.assertIn("c_region = 'AMERICA'" if width == 25 else "c_nation = s_nation", sql)
            self.assertNotIn("LIMIT", sql)

    def test_alias_flat_and_all_shapes(self):
        for case in workload.cases():
            if case["query_id"] in workload.EXCLUDED:
                continue
            sql = workload.flat_sql(case["sql"], self.schema)
            self.assertIn("FROM lineorder_flat", sql)
            self.assertNotIn("lo.lo_", sql)
            self.assertNotIn("d.d_year", sql)
            self.assertNotIn("c_region = 1", sql)

    def test_custom1_dialect_keeps_or(self):
        case = next(c for c in workload.cases() if c["query_id"] == "custom1")
        sql, changes = workload.effective(case, "clickhouse", "star", self.schema)
        self.assertIn("OR lo_commitdate=d_datekey", sql)
        self.assertTrue(changes)

    def test_native_framing_has_no_marker_queries_or_extra_repeats(self):
        case = workload.cases()[0]
        items = [dict(case=case, sql=case["sql"]) for _ in range(4)]
        for engine in ("duckdb", "clickhouse"):
            text = run.query_input(items, engine)
            self.assertEqual(text.count(case["sql"]), 4)
            self.assertNotIn("FORMAT Null", text)
            self.assertNotIn("SELECT '__", text)
            self.assertTrue(text.endswith("\n"))
        text = run.query_input(items, "duckdb")
        self.assertIn(".timer on\n", text)
        self.assertNotIn(".timer on 6", text)
        self.assertIn('.nullvalue "\\\\N"', text)

    def test_idle_archive_keeps_every_byte_and_no_raw_duplicate(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            payload = (b"native header\n  a,b  \t\\N\n" * 10000) + b"last\n"
            (root / "stdout.log").write_bytes(payload)
            with patch.object(run, "no_engines") as guard:
                status = run.archive_stdout(root)
            guard.assert_called_once()
            self.assertFalse((root / "stdout.log").exists())
            self.assertEqual(gzip.decompress((root / "stdout.log.gz").read_bytes()), payload)
            self.assertEqual(status["raw_bytes"], len(payload))
            self.assertLess(status["archive_bytes"], status["raw_bytes"])

    def test_idle_archive_preserves_raw_on_failed_verification(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "stdout.log").write_bytes(b"untouched complete result\n")
            with patch.object(run, "no_engines"), patch.object(run.gzip, "open", side_effect=OSError("bad archive")):
                with self.assertRaises(OSError):
                    run.archive_stdout(root)
            self.assertEqual((root / "stdout.log").read_bytes(), b"untouched complete result\n")
            self.assertFalse((root / "stdout.log.gz").exists())

    def test_teardown_waits_for_server_after_launcher_exit(self):
        launcher = Mock()
        launcher.poll.return_value = 0
        with patch.object(run, "owned_servers", side_effect=[[123], []]) as owned, patch.object(run.time, "sleep") as pause:
            run.stop(launcher, Path("/owned-test-server"))
        self.assertEqual(owned.call_count, 2)
        pause.assert_called_once_with(0.1)

    def test_resume_validates_completed_identity_and_never_replays_unknown(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            items = [dict(case={"sql": "SELECT 170019", "timeout_sec": 120}, phase="cold", trial=0)]
            expected = run.query_input([dict(items[0], sql=items[0]["case"]["sql"])], "duckdb")
            (root / "stdin.sql").write_text(expected)
            info = dict(index=2, engine="duckdb", variant="star", tag="toy",
                        returncode=0, finished_utc="2026-12-10")
            (root / "process.json").write_text(json.dumps(info))
            self.assertEqual(run.previous_instance(root, 2, "duckdb", "star", "toy", items), info)
            (root / "stdin.sql").write_text(expected + "SELECT 1;\n")
            with self.assertRaises(RuntimeError):
                run.previous_instance(root, 2, "duckdb", "star", "toy", items)
            (root / "stdin.sql").write_text(expected)
            del info["returncode"]
            (root / "process.json").write_text(json.dumps(info))
            with self.assertRaises(RuntimeError):
                run.previous_instance(root, 2, "duckdb", "star", "toy", items)


if __name__ == "__main__":
    unittest.main()
