import unittest

from analyze import allocation_model, capacity, size_value


class AnalysisTests(unittest.TestCase):
    def test_nested_sizes_and_missing_reference(self):
        self.assertEqual(size_value("op8(op4($rows,2),1)", {"rows": 37}), 74)
        self.assertEqual(size_value("op6(257,128)", {}), 3)
        with self.assertRaises(KeyError):
            size_value("$missing", {})

    def test_fail_closed_expressions(self):
        for expression in ("op99(1,2)", "op4(18446744073709551615,2)", "garbage"):
            with self.assertRaises(ValueError):
                size_value(expression, {})

    def test_capacity_boundary(self):
        self.assertEqual(capacity(1), 1)
        self.assertEqual(capacity(2**20), 1572864)
        self.assertEqual(capacity(2**20+1), 2**20+1)

    def test_scratch_is_byte_capacity_not_typed_capacity(self):
        plan = "buffer\tslot\t2\t8\t6\nensure\tslot\t300000\n"
        result = allocation_model(plan, 100, [], 10_000_000)
        self.assertEqual(result["events"][0]["replacement_bytes"], 2400000)
        self.assertEqual(result["events"][0]["required_bytes"], 2400116)

    def test_growth_counts_old_and_new(self):
        plan = "buffer\tslot\t2\t8\t6\nensure\tslot\t2\nensure\tslot\t4\n"
        result = allocation_model(plan, 100, [], 160)
        self.assertEqual(result["first_rejected"]["previous_bytes"], 24)
        self.assertEqual(result["first_rejected"]["required_bytes"], 188)
        self.assertEqual(result["hypothetical_peak_bytes"], 188)

    def test_scan_typed_capacity_and_pinned_total(self):
        result = allocation_model("prefix\ttotal\t256\n", 0, [123], 1000)
        self.assertEqual(result["events"][0]["replacement_bytes"], 8)
        self.assertEqual(result["hypothetical_peak_bytes"], 40)  # prepared 16 +overflow 4 +scan 8 +pinned 12

    def test_unknown_operations_and_incomplete_totals(self):
        with self.assertRaises(ValueError):
            allocation_model("loop\tx\n", 0, [], 1000)
        with self.assertRaises(ValueError):
            allocation_model("", 0, [1], 1000)
        with self.assertRaises(StopIteration):
            allocation_model("prefix\ttotal\t256\n", 0, [], 1000)


if __name__ == "__main__":
    unittest.main()
