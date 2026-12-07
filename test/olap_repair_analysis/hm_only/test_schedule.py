import unittest
from run import MEASURED, BLOCKED, schedule


class ScheduleChecks(unittest.TestCase):
    def test_exact_matrix_and_limit(self):
        cases = [dict(id=name + "--s0", query_id=name) for name in MEASURED]
        jobs = list(schedule(cases, 3))
        self.assertEqual(len(jobs), 108)
        groups = {}
        for job in jobs:
            self.assertNotIn(job["query"], BLOCKED)
            self.assertEqual(job["variant"], "hm-only")
            self.assertEqual(job["mode"], "window")
            groups.setdefault((job["query"], job["traces"]), []).append(job["block"])
        self.assertEqual(len(groups), 36)
        self.assertTrue(all(sorted(blocks) == [0, 1, 2] for blocks in groups.values()))
        with self.assertRaises(ValueError):
            list(schedule(cases, 4))


if __name__ == "__main__":
    unittest.main()
