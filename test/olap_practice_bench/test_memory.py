import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).parent))
import memory


class MemoryCalculationTests(unittest.TestCase):
    def test_capacity_boundary(self):
        self.assertEqual(memory.capacity(1), 1)
        self.assertEqual(memory.capacity(2**20), 2**20 + 2**19)
        self.assertEqual(memory.capacity(2**20 + 1), 2**20 + 1)

    def test_growth_retains_old_allocation_until_replacement(self):
        ledger = memory.Ledger(100, 1000)
        ledger.reserve("array", 100)
        self.assertEqual(ledger.events[-1]["required_bytes"], 266)
        ledger.reserve("array", 200)
        self.assertEqual(ledger.events[-1]["required_bytes"], 566)
        self.assertEqual(sum(ledger.owners.values()), 416)
        before = len(ledger.events)
        ledger.reserve("array", 201)
        self.assertEqual(len(ledger.events), before)

    def test_prefix_staging_is_temporary(self):
        ledger = memory.Ledger(100, 1000)
        ledger.prefix(600)
        self.assertEqual(ledger.owners["prefix-scratch"], 48)
        self.assertEqual(sum(ledger.owners.values()), 168)
        self.assertEqual(ledger.events[-1]["required_bytes"], 180)
        self.assertNotIn("pinned-prefix", ledger.owners)

    def test_projection_peak_and_dead_scratch_release(self):
        rows = 2**21
        plan = "\n".join((
            "buffer\tdead\t5\t1", "buffer\tp0\t3\t8", "buffer\tp1\t8\t16",
            "buffer\tv0\t5\t1", "buffer\tv1\t5\t1", "buffer\tpermutation\t2\t8",
            "ensure\tdead\t2048", "release\tdead",
            f"ensure\tp0\t{rows}", f"ensure\tp1\t{rows}",
            f"ensure\tv0\t{rows}", f"ensure\tv1\t{rows}",
            f"ensure\tpermutation\t{rows}", f"columns\t{rows}\t8\t16"))
        estimate = memory.model(plan, 100, 10_000_000, 1, rows)
        expected = 100 + 2 * rows * 24 + rows * 2 + rows * 8 + 2 * 393216 + 16
        self.assertEqual(estimate["modeled_device_peak_bytes"], expected)
        self.assertNotIn("dead", estimate["execution_end_owners"])
        self.assertEqual(estimate["device_peak_breakdown_bytes"]["output_bitmap_capacity"], 786432)
        self.assertEqual(estimate["post_execution_retained_bytes"],
                         100 + rows * 24 + 786432 + 16)


if __name__ == "__main__":
    unittest.main()
