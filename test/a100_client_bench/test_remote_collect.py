#!/usr/bin/env python3
import json
from pathlib import Path
import tempfile
import unittest

import remote_collect as collect


class CollectionMetadataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.directory = self.root / "batch"
        self.directory.mkdir()
        self.batch = dict(setup_requests=3, items=[
            dict(case=dict(id="fixture--s0", query_id="fixture", statement_index=0),
                 phase=phase) for phase in ("cold", "hot1")])

    def event(self, index, complete=True, error=None):
        return dict(event="request", index=index, complete=complete,
                    client_display_ms=2.5 if complete else None,
                    output_bytes=10, error=error)

    def events(self, *values):
        (self.directory / "client-events.jsonl").write_text(
            "".join(json.dumps(value) + "\n" for value in values))

    def test_prepare_preserves_input_sql_and_exact_timeout(self):
        collect.requests(self.directory, [("SELECT 'a;b';", 120000), (r"\limit all", 10000)])
        self.assertEqual((self.directory / "request-0.sql").read_text(), "SELECT 'a;b';\n")
        self.assertIn("\t120000\t", (self.directory / "requests.tsv").read_text())

    def test_metadata_keeps_native_and_engine_intervals_separate(self):
        self.events(self.event(3))
        (self.directory / "response-3.raw").write_text(
            "Rows returned: 17\nGenerated execute time: 0.4 ms\n"
            "Timing model: pcuda-modules-overlap-exp-v1\nTotal query time: 1.1 ms\n"
            "--- End ---\ncrystal> ")
        records = collect.execution_records(self.directory, self.batch)
        self.assertEqual(records[0]["client_display_ms"], 2.5)
        self.assertEqual(records[0]["requested_result_ms"], 1.1)
        self.assertIsNone(records[0]["summary_ms"])
        self.assertEqual(records[0]["rows_returned"], 17)
        self.assertEqual(records[0]["rows_shown"], 17)
        self.assertEqual(records[0]["correctness"], "deferred-host-only-after-user-shutdown")
        self.assertEqual(records[1]["outcome"], "not-executed")

    def test_sql_error_does_not_prevent_later_scheduled_response(self):
        self.events(self.event(3), self.event(4))
        (self.directory / "response-3.raw").write_text("[ERROR] fixture refusal\ncrystal> ")
        (self.directory / "response-4.raw").write_text("Rows returned: 1\ncrystal> ")
        records = collect.execution_records(self.directory, self.batch)
        self.assertEqual(records[0]["outcome"], "query-error")
        self.assertEqual(records[1]["outcome"], "executed")
        self.assertEqual(records[1]["temperature_status"], "repeat-after-error")

    def test_timeout_keeps_remaining_tail_unexecuted(self):
        self.events(self.event(3, False, "Client output deadline exceeded"))
        records = collect.execution_records(self.directory, self.batch)
        self.assertEqual(records[0]["outcome"], "timeout")
        self.assertIsNone(records[0]["client_display_ms"])
        self.assertEqual(records[1]["outcome"], "not-executed")

    def test_missing_engine_summary_is_not_inferred(self):
        self.events(self.event(3))
        (self.directory / "response-3.raw").write_text("Rows returned: 1\ncrystal> ")
        record = collect.execution_records(self.directory, self.batch)[0]
        self.assertIsNone(record["summary_ms"])
        self.assertEqual(record["client_display_ms"], 2.5)

    def test_total_rows_and_displayed_rows_are_independent(self):
        self.events(self.event(3))
        (self.directory / "response-3.raw").write_text(
            "Rows returned: 119994746\nRows shown: 1000\ncrystal> ")
        row = collect.execution_records(self.directory, self.batch)[0]
        self.assertEqual(row["rows_returned"], 119994746)
        self.assertEqual(row["rows_shown"], 1000)
        self.assertEqual(row["output_row_limit"], 1000)

    def test_selected_data_path_is_not_hardcoded_to_sf10(self):
        root = self.root / "workspace"
        selected = root / "data/sf20"
        env = collect.db_environment(root, selected)
        self.assertEqual(env["CRYSTAL_DATA_DIR"], str(selected))

    def test_json_outputs_are_exclusive(self):
        path = self.directory / "fixture.json"
        collect.write(path, {"fixture": True})
        with self.assertRaises(FileExistsError):
            collect.write(path, {"fixture": False})


if __name__ == "__main__":
    unittest.main()
