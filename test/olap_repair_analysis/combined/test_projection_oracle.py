import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
import numpy as np
from projection_oracle import ProjectionOracle, ExpectedProjection, SQL


class ProjectionChecks(unittest.TestCase):
    def setUp(self):
        n = 132
        self.a = {
            "c_custkey": np.array([1, 2], dtype="<i4"), "s_suppkey": np.array([1, 2], dtype="<i4"),
            "c_nation": np.array([b"N1", b"N2"]), "s_nation": np.array([b"N1", b"N2"]),
            "c_region": np.array([b"AMERICA", b"ASIA"]),
            "lo_orderkey": (np.arange(n) // 3).astype("<i4"),
            "lo_revenue": ((np.arange(n) % 7) * 10).astype("<i4"),
            "lo_supplycost": np.full(n, 35, dtype="<i4"),
            "lo_custkey": ((np.arange(n) % 2) + 1).astype("<i4"),
            "lo_suppkey": (((np.arange(n) // 2) % 2) + 1).astype("<i4"),
        }
        self.db = sqlite3.connect(":memory:")
        self.db.executescript(
            "CREATE TABLE customer(c_custkey INTEGER,c_nation TEXT,c_region TEXT);"
            "CREATE TABLE supplier(s_suppkey INTEGER,s_nation TEXT);"
            "CREATE TABLE lineorder(lo_orderkey INTEGER,lo_revenue INTEGER,lo_supplycost INTEGER,lo_custkey INTEGER,lo_suppkey INTEGER);")
        self.db.executemany("INSERT INTO customer VALUES(?,?,?)", [(1, "N1", "AMERICA"), (2, "N2", "ASIA")])
        self.db.executemany("INSERT INTO supplier VALUES(?,?)", [(1, "N1"), (2, "N2")])
        self.db.executemany("INSERT INTO lineorder VALUES(?,?,?,?,?)",
                           [tuple(int(self.a[name][i]) for name in
                                  ("lo_orderkey", "lo_revenue", "lo_supplycost", "lo_custkey", "lo_suppkey")) for i in range(n)])
        self.oracle = ProjectionOracle(self.a)
        self.temp = tempfile.TemporaryDirectory(prefix="projection-oracle-", dir="/tmp/opencode")

    def tearDown(self):
        self.db.close()
        self.temp.cleanup()

    def dump(self, name, rows):
        path = Path(self.temp.name) / name
        path.mkdir()
        columns = []
        for i in range(len(rows[0])):
            prefix = "column-" + str(i)
            values = [row[i] for row in rows]
            is_text = isinstance(values[0], str)
            columns.append(dict(name=str(i), prefix=prefix, type="Text" if is_text else "Int64", nullable=False))
            if is_text:
                encoded = [v.encode("utf-8") for v in values]
                offsets = np.concatenate(([0], np.cumsum([len(v) for v in encoded]))).astype("<u8")
                offsets.tofile(path / (prefix + ".offsets"))
                (path / (prefix + ".bytes")).write_bytes(b"".join(encoded))
            else:
                np.array(values, dtype="<i8").tofile(path / (prefix + ".values"))
        (path / "schema.json").write_text(json.dumps(dict(format="repair-full-dump-v1", rows=len(rows), columns=columns)))
        return path

    def test_all_seven_against_sqlite_full_and_window(self):
        for name, sql in SQL.items():
            rows = self.db.execute(sql).fetchall()
            expected = ExpectedProjection(self.oracle, name, sql)
            expected.check_window(dict(rows=rows, row_count=len(rows)))
            result = expected.check_complete(self.dump(name, rows))
            self.assertEqual(result["cells"], len(rows) * len(rows[0]))

    def test_complete_order_is_not_assumed_without_order_by(self):
        name = "proj_02_two_columns"
        rows = list(reversed(self.db.execute(SQL[name]).fetchall()))
        ExpectedProjection(self.oracle, name, SQL[name]).check_complete(self.dump("shuffled", rows))

    def test_wrong_value_and_excess_duplicate_are_rejected(self):
        name = "proj_02_two_columns"
        rows = self.db.execute(SQL[name]).fetchall()
        expected = ExpectedProjection(self.oracle, name, SQL[name])
        wrong = rows.copy(); wrong[0] = (rows[0][0], 999999)
        with self.assertRaises(ValueError):
            expected.check_complete(self.dump("wrong", wrong))
        wrong = rows.copy(); wrong[1] = wrong[0]
        with self.assertRaises(ValueError):
            expected.check_window(dict(rows=wrong, row_count=len(rows)))

    def test_topn_checks_ranks_and_payload_without_requiring_tie_order(self):
        name = "topn_02_order_by_projection"
        rows = self.db.execute(SQL[name]).fetchall()
        expected = ExpectedProjection(self.oracle, name, SQL[name])
        expected.check_complete(self.dump("top-correct", rows))
        wrong = rows.copy(); wrong[0] = (99999, wrong[0][1])
        with self.assertRaises(ValueError):
            expected.check_complete(self.dump("top-payload", wrong))
        with self.assertRaises(ValueError):
            expected.check_complete(self.dump("top-order", list(reversed(rows))))

    def test_sql_and_foreign_key_boundaries(self):
        with self.assertRaises(ValueError):
            ExpectedProjection(self.oracle, "proj_01_single_column", "select lo_revenue from lineorder")
        broken = dict(self.a); broken["lo_custkey"] = np.array([0], dtype="<i4")
        with self.assertRaises(ValueError):
            ProjectionOracle(broken)


if __name__ == "__main__":
    unittest.main()
