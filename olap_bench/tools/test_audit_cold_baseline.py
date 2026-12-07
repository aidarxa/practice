"""Small independent physical examples and lossless comparisons; no GPU."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import audit_cold_baseline as audit


class AuditTests(unittest.TestCase):
    def test_exact_int64_is_not_compared_as_float(self):
        record = dict(row_count=1, rows=[[9007199254740993]])
        want = dict(rows=[[9007199254740993]], ordered=False)
        self.assertIsNone(audit.compare(record, want))
        record["rows"] = [[9007199254740992.0]]
        self.assertIsNotNone(audit.compare(record, want))

    def test_floating_precision_and_type_are_explicit(self):
        want = dict(rows=[[1.25]], ordered=False)
        self.assertIsNone(audit.compare(dict(row_count=1, rows=[[1.25+1e-10]]), want))
        self.assertIsNotNone(audit.compare(dict(row_count=1, rows=[[1]]), want))
        self.assertIsNotNone(audit.compare(dict(row_count=1, rows=[[float("nan")]]), want))

    def test_display_window_does_not_hide_wrong_complete_distinct_count(self):
        record = dict(row_count=2557, rows=[[1996]]*1000)
        self.assertIsNotNone(audit.compare(record, dict(rows=[[1992], [1993]], ordered=False)))

    def test_signed_integer_group_sum_and_mask(self):
        result = np.zeros(2, dtype=np.int64)
        audit.group_add(result, np.array([0, 0, 1]), np.array([-3, 5, 9], dtype=np.int64),
                        np.array([True, True, False]))
        self.assertEqual(list(result), [2, 0])

    def test_or_join_deduplicates_same_date_and_keeps_distinct_dates(self):
        values = {
            "lo_orderkey": [1, 2, 3], "lo_revenue": [10, 20, 30], "lo_supplycost": [7, 22, 10],
            "lo_quantity": [5, 15, 30], "lo_discount": [1, 2, 3], "lo_extendedprice": [100, 200, 300],
            "lo_custkey": [1, 2, 1], "lo_suppkey": [1, 2, 1], "lo_partkey": [1, 2, 1],
            "lo_orderdate": [19920101, 19920101, 19970101], "lo_commitdate": [19920101, 19930101, 20000101],
            "c_custkey": [1, 2], "s_suppkey": [1, 2], "p_partkey": [1, 2], "p_size": [5, 15],
            "d_datekey": [19920101, 19930101, 19970101], "d_year": [1992, 1993, 1997],
            "c_nation": [b"A", b"B"], "s_nation": [b"A", b"B"],
            "c_region": [b"AMERICA", b"ASIA"], "s_region": [b"AMERICA", b"ASIA"],
            "p_category": [b"MFGR#12", b"MFGR#22"],
        }
        physical = SimpleNamespace(arrays={key: np.array(value) for key, value in values.items()})
        expected, constants, n = audit.physical_expectations(physical)
        self.assertEqual(n, 3)
        self.assertEqual(expected["mht_02_or_join_dedup"]["rows"], [[1992, 2], [1993, 1], [1997, 1]])
        self.assertEqual(expected["custom1"]["rows"], [[1992, 30], [1993, 20], [1997, 30]])
        self.assertEqual(expected["group_01_year_sum"]["rows"], [[1992, 30], [1997, 30]])
        self.assertEqual(expected["distinct_02_count_distinct"]["rows"], [[2]])
        self.assertEqual(expected["agg_06_aggregate_expression"]["rows"], [[1400, 7.0]])
        self.assertEqual(constants["three_valued_logic__s1"], 1)


if __name__ == "__main__":
    unittest.main()
