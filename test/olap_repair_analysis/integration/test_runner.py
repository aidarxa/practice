import importlib.util
from pathlib import Path
import unittest
import tempfile
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("integrated_runner", Path(__file__).with_name("run.py"))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
spec = importlib.util.spec_from_file_location("integrated_analysis", Path(__file__).with_name("analyze_cli.py"))
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


class ScheduleChecks(unittest.TestCase):
    def test_limit_and_exact_matrix(self):
        cases = [dict(id=name + "--s0", query_id=name) for name in runner.previous.MEASURED]
        jobs = list(runner.schedule(cases, 3))
        self.assertEqual(len(jobs), 108)
        conditions = {}
        for job in jobs:
            self.assertEqual(job["variant"], "integrated")
            self.assertEqual(job["mode"], "window")
            conditions.setdefault((job["query"], job["traces"]), []).append(job["block"])
        self.assertEqual(len(conditions), 36)
        self.assertTrue(all(sorted(blocks) == [0, 1, 2] for blocks in conditions.values()))
        with self.assertRaises(ValueError):
            list(runner.schedule(cases, 4))

    def test_dictionary_segments_use_values_not_keys(self):
        with patch.object(analysis.baseline, "segments", return_value={0: "first", 1: "repeat"}), \
                patch.object(analysis, "convert", side_effect=lambda text: {"source": text}):
            self.assertEqual(analysis.measurements("raw", 2),
                             [{"source": "first"}, {"source": "repeat"}])

    def test_collection_log_is_not_a_process(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            root = Path(tmp)
            (root / "processes").mkdir()
            (root / "processes/actions.jsonl").write_text("{}\n")
            process = root / "processes/b00"
            process.mkdir()
            self.assertEqual(analysis.process_directories(root), [process])


if __name__ == "__main__":
    unittest.main()
