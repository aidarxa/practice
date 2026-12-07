"""Проверки организации опыта; это не GPU и не измеритель времени."""
import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location("having_runner", Path(__file__).with_name("run.py"))
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


class RunnerChecks(unittest.TestCase):
    def test_schedule(self):
        cases = [{"id": "a"}, {"id": "b"}]
        schedule = list(RUNNER.schedule(cases, 7))
        self.assertEqual(len(schedule), 84)
        self.assertEqual(len(set(schedule)), 84)
        for block in range(7):
            part = [r for r in schedule if r[0] == block]
            self.assertEqual(len(part), 12)
        self.assertNotEqual(schedule[0][1:3], schedule[12][1:3])

    def test_oracle_format_order_and_multiplicity(self):
        expected = {"rows": [[1992, 0], [1993, -5]], "ordered": False}
        self.assertTrue(RUNNER.correct_rows([(1993, -5), (1992, 0)], 2, expected))
        self.assertFalse(RUNNER.correct_rows([(1992, 0), (1992, 0)], 2, expected))
        self.assertFalse(RUNNER.correct_rows([(1992, 0)], 2, expected))
        expected["ordered"] = True
        self.assertFalse(RUNNER.correct_rows([(1993, -5), (1992, 0)], 2, expected))
        self.assertTrue(RUNNER.correct_rows([(1992, 0), (1993, -5)], 2, expected))

    def test_config_preserves_data_and_guard(self):
        template = "data_dir=/example/sf10\nmemory_guard_enabled=on\njit_jobs=4\n"
        config = RUNNER.configuration(template, Path("/new/run"), traces=True, reuse="on")
        self.assertIn("data_dir=/example/sf10\n", config)
        self.assertIn("memory_guard_enabled=on\n", config)
        self.assertIn("jit_jobs=4\n", config)
        self.assertIn("jit_traces=on\n", config)
        self.assertIn("jit_artifact_dir=/new/run/modules\n", config)


if __name__ == "__main__":
    unittest.main()
