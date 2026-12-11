#!/usr/bin/env python3
import unittest

import timing_tables


class TimingTableTests(unittest.TestCase):
    @staticmethod
    def inputs():
        cases = [dict(id=f"fixture--s{i}", query_id="fixture", statement_index=i) for i in range(3)]
        records = []
        for case in cases:
            for position, phase in enumerate(("cold", "hot1", "hot2", "hot3", "session-first")):
                records.append(dict(case_id=case["id"], query_id=case["query_id"],
                                    phase=phase, position=case["statement_index"] + 1,
                                    outcome="executed", temperature_status=phase,
                                    client_full_output_ms=[10, 4, 2, 3, 5][position],
                                    summary_ms=1))
        return dict(cases=cases), records

    def test_multiple_statements_are_not_merged_by_query_id(self):
        series, records = self.inputs()
        summary, session = timing_tables.tables(series, records)
        self.assertEqual(len(summary), 3)
        self.assertEqual(len(session), 3)
        self.assertEqual([r["position"] for r in session], [1, 2, 3])
        self.assertEqual(summary[0]["hot_median_ms"], 3)
        self.assertEqual(summary[0]["hot_min_ms"], 2)
        self.assertEqual(summary[0]["hot_max_ms"], 4)

    def test_repeats_after_failure_are_not_called_hot(self):
        series, records = self.inputs()
        records[0]["outcome"] = "query-error"
        for record in records[1:4]:
            record["temperature_status"] = "repeat-after-error"
        summary, _ = timing_tables.tables(series, records)
        self.assertIsNone(summary[0]["hot_median_ms"])
        self.assertIsNone(summary[0]["hot_min_ms"])

    def test_refusal_timing_is_retained_and_summary_not_inferred(self):
        series, records = self.inputs()
        records[0].update(outcome="query-error", summary_ms=None)
        summary, _ = timing_tables.tables(series, records)
        self.assertEqual(summary[0]["cold_status"], "query-error")
        self.assertEqual(summary[0]["cold_client_full_output_ms"], 10)
        self.assertIsNone(summary[0]["cold_summary_ms"])

    def test_missing_scheduled_record_is_not_silently_ignored(self):
        series, records = self.inputs()
        with self.assertRaises(ValueError):
            timing_tables.tables(series, records[1:])

    def test_display_series_does_not_relabel_full_output_latency(self):
        series, records = self.inputs()
        series["metric"] = "client_display_ms"
        for record in records:
            record["client_display_ms"] = record.pop("client_full_output_ms")
            record.update(rows_returned=119994746, rows_shown=1000)
        summary, _ = timing_tables.tables(series, records)
        self.assertEqual(summary[0]["cold_client_display_ms"], 10)
        self.assertNotIn("cold_client_full_output_ms", summary[0])
        self.assertEqual(summary[0]["cold_rows_returned"], 119994746)
        self.assertEqual(summary[0]["cold_rows_shown"], 1000)


if __name__ == "__main__":
    unittest.main()
