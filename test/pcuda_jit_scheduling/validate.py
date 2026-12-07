#!/usr/bin/env python3
"""Независимая offline-проверка корпуса и длинной сессии, не измеритель времени."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
from run import ROOT, BLOCKED, baseline


class Oracle:
    def __init__(self, reference):
        self.reference = reference
        self.native = baseline.load("jit_native_checker", "test/ssb_native_data/validate.py")
        self.audit = baseline.load("jit_physical_checker", "olap_bench/tools/audit_cold_baseline.py")
        self.typed = baseline.load("jit_rows_checker", "test/pcuda_stage1/validate_cli.py")
        self.timing = baseline.load("jit_timing_checker", "olap_bench/tools/run_olap_bench.py")
        self.projection = baseline.load("jit_projection_checker", "test/olap_repair_analysis/combined/projection_oracle.py")
        self.physical = self.audit.PhysicalOracle(ROOT / "data/ssb/sf10")
        self.complete, self.constants, self.fact_count = self.audit.physical_expectations(self.physical)
        self.complete["group_02_year_brand_sum_q21_shape"] = dict(
            rows=[[total, year, brand] for year, brand, total in reference["sql"]["q21"]], ordered=False)
        self.parameters = json.loads((ROOT / "build/olap-repair-analysis/memory-20261205-v1/parameters-v1/expected.json").read_text())
        for query in ("custom2", "custom4"):
            self.complete[query] = dict(rows=self.parameters[query + "-original"]["rows"], ordered=False)
        self.tables = dict(zip(("health_01_count_lineorder", "health_02_count_customer", "health_03_count_part",
                                "health_04_count_supplier", "health_05_count_ddate"),
                               ("LINEORDER", "CUSTOMER", "PART", "SUPPLIER", "DDATE")))
        self.counts = {kind: self.physical.count(kind) for kind in ("ddate", "same-nation")}

    def check(self, case, text, ready=False):
        query = case["query_id"]
        record = dict(query=query, case_id=case["id"], sql=case["sql"])
        if query in BLOCKED:
            if "[ERROR] Insufficient GPU memory:" not in text or "--- Result ---" in text:
                raise ValueError("Ожидаемый memory guard отказ не подтверждён: " + query)
            return dict(record, expected_refusal=True)
        if "[ERROR]" in text:
            raise ValueError("Неожиданный отказ " + query + ": " + text[-2000:])
        columns, rows, count = self.typed.parse_rows(text)
        record.update(columns=columns, rows=[list(row) for row in rows], row_count=count)
        key = query + "__s" + str(case["statement_index"])
        if query in self.native.QUERIES:
            wanted = self.reference["sql"][query]
            if count != len(wanted) or Counter(self.native.canonical(query, columns, rows)) != Counter(map(tuple, wanted)):
                raise ValueError("Независимый SSB ответ не совпал: " + query)
            scope = "complete-ssb"
        elif query in self.projection.SQL:
            scope = "projection-pending"
        elif query in self.tables:
            if rows != [(self.reference["row_counts"][self.tables[query]],)] or count != 1:
                raise ValueError("Неверное число исходных строк")
            scope = "table-count"
        elif query in self.complete or key in self.complete:
            error = self.audit.compare(record, self.complete[query if query in self.complete else key])
            if error:
                raise ValueError(query + ": " + error)
            scope = "complete-small"
        elif query in self.constants or key in self.constants:
            value = self.constants[query if query in self.constants else key]
            if count != self.fact_count or any(row != (value,) for row in rows):
                raise ValueError("Неверный Boolean/count")
            scope = "constant-and-count"
        else:
            kind = "ddate" if query == "proj_05_select_star_small_dimension" else "same-nation"
            if query not in ("proj_05_select_star_small_dimension", "stress_02_wide_star_customer_supplier") or count != self.counts[kind]:
                raise ValueError("Нет независимого oracle/count: " + query)
            self.physical.rows(record, kind)
            scope = "wide-count-and-visible-payload"
        metrics = self.timing.parse_metrics(text)
        zero = all(metrics.get("module_" + key + "_calls") == 0 for key in baseline.EVENTS)
        if ready and not zero:
            raise ValueError("Готовый повтор/возврат вызвал S1: " + query)
        return dict(record, correct=True, scope=scope, ready=ready, zero_module_work=zero)

    def projections(self, records):
        oracle = self.projection.ProjectionOracle(self.physical.arrays)
        for query in self.projection.SQL:
            matching = [record for record in records if record["query"] == query and record.get("correct")]
            if not matching:
                continue
            expected = self.projection.ExpectedProjection(oracle, query, matching[0]["sql"])
            for record in matching:
                expected.check_window(record)
                record["scope"] = "projection-count-and-visible-payload"


def corpus(oracle, source):
    cases = {case["id"]: case for case in json.loads((source / "cases.json").read_text())}
    records = []
    for directory in sorted(source.iterdir()):
        command = directory / "command.json"
        if not directory.is_dir() or not command.is_file() or directory.name.endswith("parameters"):
            continue
        command = json.loads(command.read_text())
        if "items" not in command:
            continue
        pieces = baseline.segments((directory / "stdout.txt").read_text(), len(command["items"]))
        for index, item in enumerate(command["items"]):
            ready = bool(item["trial"]) or item.get("ready_return", False)
            record = oracle.check(cases[item["case_id"]], pieces[index] or "", ready)
            records.append(dict(record, directory=directory.name, **item))
    oracle.projections(records)
    return records


def parameters(oracle, source):
    cases = {case["id"]: case for case in json.loads((source / "parameters.json").read_text())}
    records = []
    for directory in sorted(source.glob("*-parameters")):
        command = json.loads((directory / "command.json").read_text())
        pieces = baseline.segments((directory / "stdout.txt").read_text(), len(command["items"]))
        for index, item in enumerate(command["items"]):
            case, text = cases[item["case_id"]], pieces[index] or ""
            if case["id"] == "having-hidden":
                if "[ERROR] HAVING aggregate expression must also appear in SELECT list" not in text or "--- Result ---" in text:
                    raise ValueError("Нет ожидаемого hidden-SUM отказа")
                records.append(dict(directory=directory.name, expected_refusal=True))
                continue
            if "[ERROR]" in text:
                raise ValueError("Неожиданный parameter отказ")
            _, rows, count = oracle.typed.parse_rows(text)
            want = oracle.parameters[case["id"].removeprefix("memory-")] if case["id"].startswith("memory-") else case["expected"]
            if count != len(want["rows"]) or Counter(rows) != Counter(map(tuple, want["rows"])):
                raise ValueError("Неверный parameter ответ")
            metric = oracle.timing.parse_metrics(text)
            zero = all(metric.get("module_" + key + "_calls") == 0 for key in baseline.EVENTS)
            if case["ready"] and not zero:
                raise ValueError("Совместимая смена параметров вызвала S1")
            records.append(dict(directory=directory.name, correct=True, ready=case["ready"], zero_module_work=zero))
    return records


def memory_checkpoints(source):
    directory = source / "overlap-reuse-forward-reverse"
    points = [json.loads(line) for line in (directory / "checkpoints.jsonl").read_text().splitlines()]
    records, event = [], None
    with (directory / "allocations.jsonl").open("rb") as stream:
        for point in points:
            while stream.tell() < point["allocation_log_bytes"]:
                event = json.loads(stream.readline())
            if stream.tell() != point["allocation_log_bytes"] or event is None:
                raise ValueError("Несовпадение границы allocation journal")
            records.append(dict(point, device_live=event["device_live"], pinned_live=event["pinned_live"],
                                owners=event["owners"]))
        for line in stream:
            event = json.loads(line)
    if len(points) != 264 or event["owners"] or event["device_live"] or event["pinned_live"]:
        raise ValueError("Неполная длинная сессия или оставшиеся владельцы")
    base = records[0]["device_live"]
    for record in records:
        if record["status"] == "error" and (record["device_live"] != base or record["pinned_live"]):
            raise ValueError("После отказа осталась query memory")
    after = {point["call"]: point for point in records if point["status"] != "before"}
    comparisons = [dict(forward=i, reverse=131-i,
                        delta_device_bytes=after[131-i]["device_live"]-after[i]["device_live"])
                   for i in range(66)]
    return dict(base_device_bytes=base, final=event, checkpoints=records,
                forward_reverse=comparisons, scope="Public PCUDA ledger, not hardware VRAM peak")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--long", action="store_true")
    args = parser.parse_args()
    run, source, output = args.run.resolve(), args.source.resolve(), args.output.resolve()
    if not (source / "collection-complete.json").is_file():
        raise ValueError("Сбор ещё не окончен")
    output.mkdir()
    reference = args.reference
    if reference is None:
        reference = output / "reference.json"
        command = [str(run / "release/bench/loader/ssb_reference"), str(ROOT / "data/ssb/sf10")]
        with reference.open("w") as out, (output / "reference.stderr").open("w") as err:
            subprocess.run(command, stdout=out, stderr=err, check=True)
        baseline.write_json(output / "reference.command.json", command)
    oracle = Oracle(json.loads(reference.read_text()))
    records = corpus(oracle, source)
    parameter_records = [] if args.long else parameters(oracle, source)
    tiny_records, manual_records = [], []
    if args.long:
        if (source / "overlap-reuse-forward-reverse/checkpoints.jsonl").is_file():
            baseline.write_json(output / "memory.json", memory_checkpoints(source))
    else:
        tiny = baseline.load("jit_tiny_checker", "test/pcuda_stage7_text/validate_gpu.py")
        blocks = re.findall(r"^__TEXT_BEGIN__ (.*?)\n(.*?)^__TEXT_END__$",
                            (source / "tiny-overlap-reuse/stdout.txt").read_text(), re.M | re.S)
        items = json.loads((source / "tiny-cases.json").read_text())
        if len(blocks) != len(items):
            raise ValueError("Неполный Text fixture")
        database = tiny.fixture()
        for item, block in zip(items, blocks):
            if block[0] != item["sql"]:
                raise ValueError("Несовпадение Text marker")
            tiny_records.append(tiny.check(item, block[1], database))
        database.close()
        for directory in sorted(source.glob("manual-*")):
            query = directory.name.removeprefix("manual-")
            blocks = re.findall(r"__SSB_RESULT_BEGIN__\n(.*?)__SSB_RESULT_END__", (directory / "stdout.txt").read_text(), re.S)
            if len(blocks) != 2:
                raise ValueError("Неполный manual SSB")
            for block in blocks:
                rows = [json.loads(line) for line in block.splitlines() if line.strip()]
                if Counter(map(tuple, rows)) != Counter(map(tuple, oracle.reference["manual"][query])):
                    raise ValueError("Неверный manual SSB")
                manual_records.append(dict(query=query, correct=True))
    report = dict(success=True, attempts=len(records),
                  correct_answers=sum(r.get("correct", False) for r in records),
                  expected_refusals=sum(r.get("expected_refusal", False) for r in records),
                  ssb_answers=sum(r.get("scope") == "complete-ssb" for r in records),
                  ready_without_module_work=sum(r.get("ready", False) and r.get("zero_module_work", False) for r in records),
                  parameter_correct=sum(r.get("correct", False) for r in parameter_records),
                  parameter_refusals=sum(r.get("expected_refusal", False) for r in parameter_records),
                  tiny_checks=len(tiny_records), manual_answers=len(manual_records),
                  scope="Complete small answers; full counts and all visible cells, not every wide payload")
    for name, value in (("records", records), ("parameters", parameter_records), ("tiny", tiny_records),
                        ("manual", manual_records), ("report", report)):
        baseline.write_json(output / (name + ".json"), value)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
