import json
from pathlib import Path
import tempfile
import unittest

import run
import ssb_client_output as client
import workload


class ClientOutputRunnerTests(unittest.TestCase):
    def test_schedule_is_52_plus_13(self):
        cases = [c for c in workload.cases() if c["class_id"] == "07_ssb_standard"]
        schedule = list(workload.schedule(cases))
        self.assertEqual(len(schedule), 14)
        self.assertEqual(sum(len(items) for _, items in schedule), 65)
        self.assertEqual(len(schedule[-1][1]), 13)

    def test_no_resource_cache_overrides(self):
        argv = client.interactive_client("nonce", "case")
        self.assertIn("TabSeparatedWithNames", argv)
        self.assertNotIn("--time", argv)
        for name in ("max_threads", "use_query_cache", "join_algorithm", "max_memory_usage"):
            self.assertFalse(any(name in word for word in argv))

    def test_request_files_contain_only_planned_sql(self):
        cases = [c for c in workload.cases() if c["class_id"] == "07_ssb_standard"]
        items = list(workload.schedule(cases))[-1][1]
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            client.prepare_requests(directory, items)
            self.assertEqual(len((directory / "requests.tsv").read_text().splitlines()), 13)
            for index, item in enumerate(items):
                text = (directory / f"request-{index}.sql").read_text()
                self.assertIn(item["case"]["sql"].strip().rstrip(";"), text)
                self.assertIn(run.PREFIX + str(index), text)
                self.assertNotIn("FORMAT Null", text)

    def test_complete_transport_without_server_success_is_not_executed(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            (directory / "client-events.jsonl").write_text(json.dumps(
                dict(event="request", index=0, complete=True, client_full_output_ms=15, output_bytes=0)) + "\n")
            (directory / "query-log.jsonl").write_text("")
            items = [dict(case={"query_id": "q11"}, phase="cold")]
            result = client.extract(directory, items)
            self.assertNotEqual(result[0]["outcome"], "executed")
            self.assertIsNone(result[0]["summary_ms"])


if __name__ == "__main__":
    unittest.main()
