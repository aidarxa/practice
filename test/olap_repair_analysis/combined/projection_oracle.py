#!/usr/bin/env python3
"""Независимые ответы семи фиксированных SQL; только после GPU-процессов."""
from collections import Counter
import json
from pathlib import Path
import numpy as np

SQL = {
    "proj_01_single_column": "select lo_orderkey from lineorder",
    "proj_02_two_columns": "select lo_orderkey, lo_revenue from lineorder",
    "proj_03_arithmetic_expr": "select lo_revenue - lo_supplycost from lineorder",
    "proj_join_01_selected_columns": "select lo_orderkey, c_nation, c_region from lineorder, customer where lo_custkey = c_custkey and c_region = 'AMERICA'",
    "proj_join_03_three_table_selected": "select lo_orderkey, c_nation, s_nation, lo_revenue from lineorder, customer, supplier where lo_custkey = c_custkey and lo_suppkey = s_suppkey and c_nation = s_nation",
    "proj_join_04_expression_after_join": "select lo_revenue - lo_supplycost, c_nation from lineorder, customer where lo_custkey = c_custkey and c_region = 'AMERICA'",
    "topn_02_order_by_projection": "select lo_orderkey, lo_revenue from lineorder order by lo_revenue desc limit 100",
}


def canonical_text(values):
    return np.array([bytes(value).split(b"\0", 1)[0] for value in values])


def shape_dtype(arrays):
    return np.dtype([(f"c{i}", array.dtype if array.dtype.kind == "S" else "<i8")
                     for i, array in enumerate(arrays)])


def packed(arrays, dtype):
    result = np.empty(len(arrays[0]), dtype=dtype)
    if any(len(array) != len(result) for array in arrays):
        raise ValueError("Independent column lengths differ")
    for i, array in enumerate(arrays):
        result[f"c{i}"] = array
    return result


class ProjectionOracle:
    def __init__(self, arrays):
        self.a = arrays
        self.cn = canonical_text(arrays["c_nation"])
        self.cr = canonical_text(arrays["c_region"])
        self.sn = canonical_text(arrays["s_nation"])
        for key in ("c_custkey", "s_suppkey"):
            if not np.array_equal(arrays[key], np.arange(1, len(arrays[key]) + 1)):
                raise ValueError("Independent dimension PK lookup is not proved")
        for name, size in (("lo_custkey", len(self.cn)), ("lo_suppkey", len(self.sn))):
            if len(arrays[name]) and (arrays[name].min() < 1 or arrays[name].max() > size):
                raise ValueError("Independent fact foreign key is out of range")

    def expected(self, query):
        a = self.a
        if query == "proj_01_single_column":
            return [a["lo_orderkey"].astype(np.int64)]
        if query == "proj_02_two_columns":
            return [a["lo_orderkey"].astype(np.int64), a["lo_revenue"].astype(np.int64)]
        if query == "proj_03_arithmetic_expr":
            return [a["lo_revenue"].astype(np.int64) - a["lo_supplycost"].astype(np.int64)]
        if query == "topn_02_order_by_projection":
            count = min(100, len(a["lo_revenue"]))
            cutoff = np.partition(a["lo_revenue"], len(a["lo_revenue"]) - count)[-count]
            selected = np.flatnonzero(a["lo_revenue"] >= cutoff)
            return [a["lo_orderkey"][selected].astype(np.int64),
                    a["lo_revenue"][selected].astype(np.int64)]
        chosen = []
        for begin in range(0, len(a["lo_orderkey"]), 1000000):
            c = a["lo_custkey"][begin:begin + 1000000] - 1
            if query == "proj_join_03_three_table_selected":
                s = a["lo_suppkey"][begin:begin + 1000000] - 1
                mask = self.cn[c] == self.sn[s]
            else:
                mask = self.cr[c] == b"AMERICA"
            chosen.append(np.flatnonzero(mask) + begin)
        fact = np.concatenate(chosen)
        c = a["lo_custkey"][fact] - 1
        if query == "proj_join_01_selected_columns":
            return [a["lo_orderkey"][fact].astype(np.int64), self.cn[c], self.cr[c]]
        if query == "proj_join_03_three_table_selected":
            s = a["lo_suppkey"][fact] - 1
            return [a["lo_orderkey"][fact].astype(np.int64), self.cn[c], self.sn[s],
                    a["lo_revenue"][fact].astype(np.int64)]
        if query == "proj_join_04_expression_after_join":
            return [a["lo_revenue"][fact].astype(np.int64) - a["lo_supplycost"][fact].astype(np.int64),
                    self.cn[c]]
        raise ValueError("Unsupported independent projection SQL")


class ExpectedProjection:
    def __init__(self, oracle, query, sql):
        if " ".join(sql.strip().rstrip(";").split()) != SQL[query]:
            raise ValueError("The fixed independent oracle does not describe this SQL")
        self.query = query
        self.arrays = oracle.expected(query)
        self.dtype = shape_dtype(self.arrays)
        self.count = min(100, len(self.arrays[0])) if query == "topn_02_order_by_projection" else len(self.arrays[0])
        self.sorted = None

    def sorted_expected(self):
        if self.sorted is None:
            self.sorted = packed(self.arrays, self.dtype)
            self.sorted.sort()
        return self.sorted

    def check_members(self, arrays):
        candidate = packed(arrays, self.dtype)
        values, counts = np.unique(candidate, return_counts=True)
        expected = self.sorted_expected()
        available = np.searchsorted(expected, values, side="right") - np.searchsorted(expected, values, side="left")
        if np.any(available < counts):
            raise ValueError("Unexpected value or excess duplicate in projection")
        if self.query == "topn_02_order_by_projection":
            want = np.sort(self.arrays[1])[-self.count:][::-1]
            if not np.array_equal(arrays[1], want):
                raise ValueError("ORDER BY/LIMIT revenue ranks or ties are wrong")

    def check_window(self, record):
        if record["row_count"] != self.count:
            raise ValueError("Independent full projection count mismatch")
        if len(record["rows"]) != min(self.count, 1000):
            raise ValueError("Incorrect visible projection extent")
        arrays = []
        for i, expected in enumerate(self.arrays):
            values = [row[i] for row in record["rows"]]
            if expected.dtype.kind == "S":
                if any(not isinstance(value, str) or len(value.encode("utf-8")) > expected.dtype.itemsize for value in values):
                    raise ValueError("Unexpected Text type/width")
                arrays.append(np.array([value.encode("utf-8") for value in values], dtype=expected.dtype))
            else:
                if any(type(value) is not int for value in values):
                    raise ValueError("Projection lost exact Int64 type")
                arrays.append(np.array(values, dtype="<i8"))
        self.check_members(arrays)

    def check_complete(self, directory):
        directory = Path(directory)
        schema = json.loads((directory / "schema.json").read_text())
        if schema["format"] != "repair-full-dump-v1" or schema["rows"] != self.count or len(schema["columns"]) != len(self.arrays):
            raise ValueError("Independent complete projection shape mismatch")
        actual = []
        for i, column in enumerate(schema["columns"]):
            prefix = directory / column["prefix"]
            if column["nullable"]:
                flags = np.memmap(str(prefix) + ".valid", dtype="u1", mode="r")
                if len(flags) != self.count or np.any(flags != 1):
                    raise ValueError("Unexpected NULL in non-NULL source projection")
            expected = self.arrays[i]
            if expected.dtype.kind == "S":
                if column["type"] != "Text":
                    raise ValueError("Text was replaced by a numeric result")
                actual.append(read_text(prefix, self.count, expected.dtype.itemsize))
            else:
                if column["type"] != "Int64" or Path(str(prefix) + ".values").stat().st_size != self.count * 8:
                    raise ValueError("Wrong Int64 type/extent")
                actual.append(np.memmap(str(prefix) + ".values", dtype="<i8", mode="r"))
        if self.query == "topn_02_order_by_projection":
            self.check_members(actual)
        elif not all(np.array_equal(left, right) for left, right in zip(actual, self.arrays)):
            ordered_actual = packed(actual, self.dtype)
            ordered_actual.sort()
            wanted = self.sorted_expected()
            for begin in range(0, self.count, 1000000):
                if not np.array_equal(ordered_actual[begin:begin + 1000000], wanted[begin:begin + 1000000]):
                    raise ValueError("Complete projection multiset mismatch")
        return dict(rows=self.count, columns=len(actual), cells=self.count * len(actual), correct=True)


def read_text(prefix, count, width):
    offsets = np.memmap(str(prefix) + ".offsets", dtype="<u8", mode="r")
    path = Path(str(prefix) + ".bytes")
    payload = np.memmap(path, dtype="u1", mode="r") if path.stat().st_size else np.empty(0, dtype="u1")
    if len(offsets) != count + 1 or offsets[0] != 0 or offsets[-1] != len(payload) or np.any(offsets[1:] < offsets[:-1]):
        raise ValueError("Invalid complete Text offsets")
    lengths = offsets[1:] - offsets[:-1]
    if np.any(lengths > width) or np.any(payload == 0):
        raise ValueError("Text width/NUL contract violation")
    result = np.zeros(count, dtype=f"S{width}")
    bytes_view = result.view("u1").reshape(count, width)
    for byte in range(width):
        present = lengths > byte
        bytes_view[present, byte] = payload[offsets[:-1][present] + byte]
    return result
