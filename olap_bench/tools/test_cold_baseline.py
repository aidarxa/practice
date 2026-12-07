"""Host-only tests; no GPU processes or performance timers."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import Mock, call, patch

spec = importlib.util.spec_from_file_location("baseline", Path(__file__).with_name("cold_baseline.py"))
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


class BaselineTests(unittest.TestCase):
    def test_split_preserves_quoted_semicolons_and_comments(self):
        self.assertEqual(baseline.statements("select 'a;--b''c'; -- skip;\nselect 2 /* ; */;"),
                         ["select 'a;--b''c'", "select 2"])
        for value in ("select 'missing", "select 1 /* missing"):
            with self.assertRaises(ValueError):
                baseline.statements(value)

    def test_manifest_has_each_statement_and_every_future(self):
        cases = baseline.manifest_cases(baseline.ROOT / "olap_bench/manifest.json")
        self.assertEqual(len(cases), 81)
        self.assertEqual(len({c["query_id"] for c in cases}), 79)
        self.assertEqual(sum(c["status"] == "future" for c in cases), 15)
        self.assertEqual(sum(c["query_id"] == "three_valued_logic" for c in cases), 3)

    def test_isolated_keeps_repeats_in_same_process(self):
        cases = baseline.manifest_cases(baseline.ROOT / "olap_bench/manifest.json")
        specs = list(baseline.process_specs(cases, 7))
        self.assertEqual(len(specs), 2296)
        for block, scenario, reuse, traces, selected in specs:
            self.assertEqual(len(selected), 1 if scenario == "isolated" else 81)
        one = specs[-1][-1]
        items, stdin = baseline.workload(one, 9, 1000)
        self.assertEqual(len(items), 9)
        self.assertEqual([v["trial"] for v in items], list(range(9)))
        self.assertIn(baseline.PREFIX + "9__", stdin)

    def test_complete_session_does_not_drop_later_statements(self):
        cases = baseline.manifest_cases(baseline.ROOT / "olap_bench/manifest.json")
        items, text = baseline.workload(cases, 9, 1000)
        self.assertEqual(len(items), 729)
        self.assertEqual(text.count("\\echo "), 730)
        self.assertEqual(sum(i["case_id"].startswith("three_valued_logic--") for i in items), 27)

    def test_order_is_paired_and_varies_by_block(self):
        cases = baseline.manifest_cases(baseline.ROOT / "olap_bench/manifest.json")
        for block in range(7):
            self.assertEqual(set(baseline.condition_order(block)), {(False, False), (False, True), (True, False), (True, True)})
            self.assertEqual({c["id"] for c in baseline.rotated(cases, block)}, {c["id"] for c in cases})
        self.assertNotEqual(baseline.condition_order(0), baseline.condition_order(1))

    def test_missing_and_failed_samples_never_get_zero_latencies(self):
        self.assertEqual(baseline.classify(None, {}), "missing")
        self.assertEqual(baseline.classify("[ERROR] Memory guard failed", {}), "memory-rejected")
        self.assertEqual(baseline.classify("[ERROR] Insufficient GPU memory", {}), "memory-rejected")
        self.assertEqual(baseline.classify("[ERROR] PCUDA module build failed", {}), "build-error")
        self.assertEqual(baseline.classify("[ERROR] unsupported SQL", {}), "sql-error")
        self.assertEqual(baseline.classify("--- Result ---", {}), "invalid-timing")
        self.assertEqual(baseline.distribution([]), {"n": 0})

    def test_marker_parser_rejects_missing_end_or_duplicate(self):
        text = f"{baseline.PREFIX}0__\nanswer\n{baseline.PREFIX}1__\n"
        self.assertEqual(baseline.segments(text, 1)[0], "answer\n")
        self.assertIsNone(baseline.segments(text + text, 1)[0])
        self.assertIsNone(baseline.segments(text.split("answer")[0], 1)[0])

    def test_interruption_reaps_only_own_process_group(self):
        child = Mock(pid=123, wait=Mock(return_value=-15))
        with patch.object(baseline.os, "killpg") as kill:
            self.assertEqual(baseline.stop_child(child), -15)
            kill.assert_called_once_with(123, baseline.signal.SIGTERM)
        child.wait.assert_called_once_with(timeout=15)

    def test_unresponsive_child_escalates_and_is_reaped(self):
        child = Mock(pid=123)
        child.wait.side_effect = [baseline.subprocess.TimeoutExpired("child", 15), -9]
        with patch.object(baseline.os, "killpg") as kill:
            self.assertEqual(baseline.stop_child(child), -9)
            self.assertEqual(kill.call_args_list,
                             [call(123, baseline.signal.SIGTERM), call(123, baseline.signal.SIGKILL)])
        self.assertEqual(child.wait.call_args_list, [call(timeout=15), call()])

    def test_already_exited_child_is_still_reaped(self):
        child = Mock(pid=123, wait=Mock(return_value=0))
        with patch.object(baseline.os, "killpg", side_effect=ProcessLookupError):
            self.assertEqual(baseline.stop_child(child), 0)
        with self.assertRaises(KeyboardInterrupt):
            baseline.interrupted(baseline.signal.SIGTERM, None)


if __name__ == "__main__":
    unittest.main()
