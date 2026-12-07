"""Synthetic offline-statistics tests; no benchmark clients are launched."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("summary", Path(__file__).with_name("summarize_cold_baseline.py"))
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


class SummaryTests(unittest.TestCase):
    def row(self, block, trial, value, outcome="executed"):
        return dict(block=block, trial=trial, total_query_ms=value, outcome=outcome, zero_module_work=trial > 0)

    def test_repeat_process_median_not_a_pool_of_independent_calls(self):
        rows = [self.row(0, i, 1) for i in range(1, 9)]
        rows += [self.row(1, i, 100+i) for i in range(1, 9)]
        samples = summary.process_samples(rows, "repeat", 9)
        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0]["total_query_ms"], 1)
        self.assertEqual(samples[1]["total_query_ms"], 104.5)

    def test_missing_failed_or_duplicate_repeat_excludes_only_its_process_estimate(self):
        rows = [self.row(0, i, i) for i in range(1, 8)]
        self.assertEqual(summary.process_samples(rows, "repeat", 9), {})
        rows.append(self.row(0, 8, 8, outcome="memory-rejected"))
        self.assertEqual(summary.process_samples(rows, "repeat", 9), {})
        rows[-1]["outcome"] = "executed"
        self.assertEqual(len(summary.process_samples(rows, "repeat", 9)), 1)
        rows.append(rows[0])
        self.assertEqual(summary.process_samples(rows, "repeat", 9), {})

    def test_pair_only_matching_blocks_and_keep_direction(self):
        left = {0: dict(total_query_ms=100), 1: dict(total_query_ms=200), 2: dict(total_query_ms=300)}
        right = {0: dict(total_query_ms=90), 1: dict(total_query_ms=220), 3: dict(total_query_ms=1)}
        result = summary.paired(left, right, "total_query_ms")
        self.assertEqual([p["block"] for p in result["pairs"]], [0, 1])
        self.assertEqual(result["delta"], dict(n=2, median=5, min=-10, max=20))
        self.assertEqual(result["after_faster"], 1)
        self.assertEqual(result["after_slower"], 1)

    def test_no_ratio_for_zero_denominator_or_nonfinite(self):
        result = summary.paired({0: dict(total_query_ms=0)}, {0: dict(total_query_ms=1)}, "total_query_ms")
        self.assertIsNone(result["pairs"][0]["percent"])
        self.assertEqual(summary.stats([float("nan"), None, True]), dict(n=0))


if __name__ == "__main__":
    unittest.main()
