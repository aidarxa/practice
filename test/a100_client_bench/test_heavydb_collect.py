import json
from pathlib import Path
import tempfile
import unittest

import heavydb_collect as collect


class HeavyDBMetadataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def extract(self, response, event):
        batch = {"items": [{"case": {"id": "sample--s0", "query_id": "sample",
                                     "statement_index": 0}, "phase": "cold"}]}
        (self.directory / "client-events.jsonl").write_text(json.dumps({
            "event": "request", "index": 1, **event,
        }))
        (self.directory / "response-1.raw").write_text(response)
        return collect.execution_records(self.directory, batch)[0]

    def test_large_result_preserves_returned_count_and_timing_boundaries(self):
        row = self.extract(
            "60000000 rows returned.\nRows shown: 1000\n"
            "Execution time: 12 ms, Total time: 23 ms\nheavysql> ",
            {"complete": True, "client_display_ms": 34},
        )
        self.assertEqual(row["outcome"], "executed")
        self.assertEqual((row["rows_returned"], row["rows_shown"]), (60000000, 1000))
        self.assertEqual((row["server_execution_ms"], row["server_total_ms"]), (12, 23))
        self.assertEqual(row["client_display_ms"], 34)
        self.assertIsNone(row["summary_ms"])

    def test_error_with_ready_prompt_is_not_success(self):
        row = self.extract("Query cannot be run on GPU.\nheavysql> ", {"complete": True})
        self.assertEqual(row["outcome"], "query-error")
        self.assertIsNone(row["rows_returned"])

    def test_timeout_remains_incomplete(self):
        row = self.extract("partial", {"complete": False, "error": "Client output deadline exceeded"})
        self.assertEqual(row["outcome"], "timeout")
        self.assertIsNone(row["client_display_ms"])

    def test_copy_keeps_whitespace_strictly_and_reports_rejects(self):
        manifest = self.directory / "dataset.manifest"
        manifest.write_text("column\td_datekey\tDDATE0\tInt32LE\t4\n"
                            "column\td_date\tDDATE1\tFixedText\t18\n")
        sql = collect.build_import_sql(manifest, self.directory)
        self.assertIn("CREATE TABLE ddate (d_datekey INTEGER NOT NULL, d_date TEXT NOT NULL)", sql)
        self.assertIn("trim_spaces='false', max_reject=0", sql)
        self.assertIn("/ddate.tbl", sql.replace("\\", "/"))


if __name__ == "__main__":
    unittest.main()
