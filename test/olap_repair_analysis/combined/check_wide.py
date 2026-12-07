#!/usr/bin/env python3
"""Точная проверка всех ячеек SELECT * по исходным файлам, без GPU helpers."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "olap_bench/tools"))
import cold_baseline as baseline

analysis = baseline.load("repair_wide_physical", "test/olap_repair_analysis/analyze.py")


class Physical:
    def __init__(self, data, kind):
        self.data = data
        self.definitions = {c["name"]: c for c in analysis.physical_bytes(data)}
        cn, sn = self.words("c_nation"), self.words("s_nation")
        for name in ("c_custkey", "s_suppkey"):
            key = self.source(name)
            if not np.array_equal(key, np.arange(1, len(key) + 1)):
                raise ValueError("Независимый поиск PK не доказан")
        lc, ls = self.source("lo_custkey"), self.source("lo_suppkey")
        chosen = []
        region = self.words("c_region")
        for begin in range(0, len(lc), 1000000):
            c, s = lc[begin:begin + 1000000].astype(np.int64) - 1, ls[begin:begin + 1000000].astype(np.int64) - 1
            if c.min() < 0 or s.min() < 0 or c.max() >= len(cn) or s.max() >= len(sn):
                raise ValueError("Неверный исходный FK")
            mask = cn[c] == sn[s] if kind == "same-nation" else region[c] == b"AMERICA"
            chosen.append(np.flatnonzero(mask) + begin)
        fact = np.concatenate(chosen)
        keys = self.keys(self.source("lo_orderkey")[fact], self.source("lo_linenumber")[fact])
        order = np.argsort(keys)
        fact, self.expected_keys = fact[order], keys[order]
        if np.any(self.expected_keys[1:] <= self.expected_keys[:-1]):
            raise ValueError("Естественный ключ результата не уникален")
        self.rows = dict(LINEORDER=fact, CUSTOMER=lc[fact].astype(np.int64) - 1)
        if kind == "same-nation":
            self.rows["SUPPLIER"] = ls[fact].astype(np.int64) - 1
        self.names = {name for name, c in self.definitions.items() if c["table"] in self.rows}
        self.count = len(fact)

    def source(self, name):
        c = self.definitions[name]
        dtype = f"S{c['source_width']}" if c["kind"] == "FixedText" else ("u1" if c["kind"] == "AsciiBoolean" else "<i4")
        return np.memmap(self.data / c["filename"], dtype=dtype, mode="r")

    def words(self, name):
        return np.array([bytes(value).split(b"\0", 1)[0] for value in self.source(name)])

    @staticmethod
    def keys(order, line):
        if np.any(order < 0) or np.any(line < 1) or np.any(line > 7):
            raise ValueError("Неверный естественный ключ")
        if int(order.max()) > (np.iinfo(np.uint64).max - 7) // 8:
            raise ValueError("Переполнение независимого ключа")
        return order.astype(np.uint64) * 8 + line.astype(np.uint64)

    def numeric(self, directory, column):
        path = directory / (column["prefix"] + ".i64")
        if column["type"] != "Int64" or path.stat().st_size != self.count * 8:
            raise ValueError("Неверный тип или размер Int64")
        return np.memmap(path, dtype="<i8", mode="r")

    def text(self, directory, column, indices, permutation):
        width = self.definitions[column["name"]]["source_width"]
        source = self.source(column["name"])
        opath, bpath = [directory / (column["prefix"] + suffix) for suffix in (".offsets", ".bytes")]
        if column["type"] != "Text" or opath.stat().st_size != (self.count + 1) * 8:
            raise ValueError("Неверный тип или размер Text")
        offsets = np.memmap(opath, dtype="<u8", mode="r")
        payload = np.memmap(bpath, dtype="u1", mode="r") if bpath.stat().st_size else np.empty(0, dtype="u1")
        if offsets[0] or offsets[-1] != len(payload) or np.any(offsets[1:] < offsets[:-1]):
            raise ValueError("Неверные смещения Text")
        for begin in range(0, self.count, 125000):
            rows = permutation[begin:begin + 125000]
            start = offsets[rows]
            lengths = offsets[rows + 1] - start
            expected = np.ascontiguousarray(source[indices[begin:begin + 125000]]).view("u1").reshape(-1, width)
            length = np.where(np.any(expected == 0, axis=1), np.argmax(expected == 0, axis=1), width)
            if not np.array_equal(lengths, length):
                raise ValueError("Не совпали длины Text")
            actual = np.zeros_like(expected)
            for byte in range(width):
                valid = lengths > byte
                actual[valid, byte] = payload[start[valid] + byte]
            if not np.array_equal(actual, np.where(np.arange(width)[None, :] < length[:, None], expected, 0)):
                raise ValueError("Не совпали байты Text")

    def check(self, directory):
        schema = json.loads((directory / "schema.json").read_text())
        columns = schema["columns"]
        if schema["rows"] != self.count or len(columns) != len(self.names) or {c["name"] for c in columns} != self.names:
            raise ValueError("Не совпали полное число строк или схема")
        named = {c["name"]: c for c in columns}
        keys = self.keys(self.numeric(directory, named["lo_orderkey"]), self.numeric(directory, named["lo_linenumber"]))
        permutation = np.argsort(keys)
        if not np.array_equal(keys[permutation], self.expected_keys):
            raise ValueError("Пропущенные, лишние или повторённые строки")
        for column in columns:
            definition = self.definitions[column["name"]]
            indices = self.rows[definition["table"]]
            if definition["kind"] == "FixedText":
                self.text(directory, column, indices, permutation)
            else:
                actual, source = self.numeric(directory, column), self.source(column["name"])
                for begin in range(0, self.count, 1000000):
                    expected = source[indices[begin:begin + 1000000]].astype(np.int64)
                    if definition["kind"] == "AsciiBoolean":
                        if np.any((expected != ord("0")) & (expected != ord("1"))):
                            raise ValueError("Неверный исходный flag")
                        expected -= ord("0")
                    if not np.array_equal(actual[permutation[begin:begin + 1000000]], expected):
                        raise ValueError("Не совпали числовые значения: " + column["name"])
        return dict(rows=self.count, columns=len(columns), cells=self.count * len(columns), correct=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.source / "collection-complete.json").is_file():
        raise ValueError("Сбор ещё не окончен")
    args.output.mkdir()
    records = []
    for kind, queries in (("customer-region", ("proj_join_02_star_customer", "stress_01_wide_star_customer")),
                          ("same-nation", ("stress_02_wide_star_customer_supplier",))):
        expected = Physical(ROOT / "data/ssb/sf10", kind)
        for query in queries:
            for reuse in (("off",) if query == "proj_join_02_star_customer" else
                          ("on",) if query == "stress_01_wide_star_customer" else ("off", "on")):
                for repeat in range(2):
                    directory = args.source / (reuse + "-" + query) / "result" / str(repeat)
                    record = dict(query=query, reuse=reuse, repeat=repeat, **expected.check(directory / "full"))
                    timing = json.loads((directory / "timing.json").read_text())
                    if repeat and any(timing[k] for k in baseline.EVENTS):
                        raise ValueError("Повтор готовил модули заново")
                    records.append(record)
                    print(query, reuse, repeat, record["cells"], "точных ячеек", flush=True)
    baseline.write_json(args.output / "report.json", dict(
        success=True, answers=len(records), cells=sum(r["cells"] for r in records), records=records,
        scope="Точные исходные PK/FK/предикат и все Int64/Text ячейки; порядок без ORDER BY не предписан."))


if __name__ == "__main__":
    main()
