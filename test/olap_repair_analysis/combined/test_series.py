import unittest
import json
from pathlib import Path
import tempfile
from series import schedule, completed, SSB, HAVING, MEMORY


class SeriesChecks(unittest.TestCase):
    def setUp(self):
        self.cases = [dict(id=name + "--s0", query_id=name) for name in SSB + HAVING + MEMORY]

    def test_exact_finite_matrix(self):
        jobs = list(schedule(self.cases, 3))
        self.assertEqual(len(jobs), 228)
        self.assertEqual(sum(j["mode"] == "full" for j in jobs), 18)
        self.assertEqual(sum(j["variant"] == "h1-control" for j in jobs), 90)
        for job in jobs:
            if job["variant"] == "h1-control":
                self.assertNotIn(job["query"], MEMORY)
                self.assertEqual(job["mode"], "window")

    def test_three_matching_plain_trace_processes_per_condition(self):
        jobs = list(schedule(self.cases, 3))
        groups = {}
        for job in jobs:
            key = job["case_id"], job["variant"], job["mode"], job["traces"]
            groups.setdefault(key, []).append(job["block"])
        self.assertEqual(len(groups), 76)
        self.assertTrue(all(sorted(blocks) == list(range(3)) for blocks in groups.values()))

    def test_more_than_three_processes_are_forbidden(self):
        with self.assertRaises(ValueError):
            list(schedule(self.cases, 4))

    def test_interrupted_process_is_not_a_complete_measurement(self):
        with tempfile.TemporaryDirectory(prefix="series-status-", dir="/tmp/opencode") as temp:
            path = Path(temp)
            (path / "result").mkdir()
            for i in range(9):
                (path / "result" / (str(i) + ".json")).write_text("{}")
            self.assertFalse(completed(path, 9))
            (path / "first-result.json").write_text("{}")
            (path / "exit.json").write_text(json.dumps(dict(returncode=1)))
            self.assertFalse(completed(path, 9))
            (path / "exit.json").write_text(json.dumps(dict(returncode=0)))
            self.assertTrue(completed(path, 9))

    def test_order_changes_without_changing_content(self):
        jobs = list(schedule(self.cases, 2))
        block0 = [j for j in jobs if j["block"] == 0]
        block1 = [j for j in jobs if j["block"] == 1]
        self.assertNotEqual(block0[0]["query"], block1[0]["query"])
        self.assertEqual(block0[0]["traces"], False)
        self.assertEqual(block1[0]["traces"], True)
        normalize = lambda j: (j["case_id"], j["variant"], j["mode"], j["traces"])
        self.assertEqual(set(map(normalize, block0)), set(map(normalize, block1)))


if __name__ == "__main__":
    unittest.main()
