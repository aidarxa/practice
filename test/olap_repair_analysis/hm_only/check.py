#!/usr/bin/env python3
"""Независимая сверка завершённых H1+M1/RID32 проверок, без GPU-запусков."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
from run import ROOT, PREVIOUS, BLOCKED, baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if not (source / "collection-complete.json").is_file():
        raise ValueError("Сбор ещё не окончен")
    output.mkdir()
    argv = [str(ROOT / "build/pcuda-release/bench/loader/ssb_reference"), str(ROOT / "data/ssb/sf10")]
    with (output / "reference.json").open("w") as out, (output / "reference.stderr").open("w") as err:
        process = subprocess.run(argv, cwd=ROOT, stdout=out, stderr=err)
    baseline.write_json(output / "reference.command.json", dict(command=argv, returncode=process.returncode))
    if process.returncode:
        raise ValueError("Независимый CPU SSB reference не прошёл")
    reference = json.loads((output / "reference.json").read_text())
    native = baseline.load("hm_native", "test/ssb_native_data/validate.py")
    audit = baseline.load("hm_audit", "olap_bench/tools/audit_cold_baseline.py")
    physical = audit.PhysicalOracle(ROOT / "data/ssb/sf10")
    complete, constants, fact_count = audit.physical_expectations(physical)
    complete["group_02_year_brand_sum_q21_shape"] = dict(
        rows=[[total, year, brand] for year, brand, total in reference["sql"]["q21"]], ordered=False)
    expected = json.loads((ROOT / "build/olap-repair-analysis/memory-20261205-v1/parameters-v1/expected.json").read_text())
    for query in ("custom2", "custom4"):
        complete[query] = dict(rows=expected[query + "-original"]["rows"], ordered=False)
    counts = {kind: physical.count(kind) for kind in ("ddate", "same-nation")}
    tables = dict(zip(("health_01_count_lineorder", "health_02_count_customer", "health_03_count_part",
                       "health_04_count_supplier", "health_05_count_ddate"),
                      ("LINEORDER", "CUSTOMER", "PART", "SUPPLIER", "DDATE")))
    typed = baseline.load("hm_rows", "test/pcuda_stage1/validate_cli.py")
    timing = baseline.load("hm_timing", "olap_bench/tools/run_olap_bench.py")
    cases = {c["id"]: c for c in json.loads((source / "cases.json").read_text())}
    projection = baseline.load("hm_projection", "test/olap_repair_analysis/combined/projection_oracle.py")
    records, parameter_records, tiny_records = [], [], []
    for reuse in ("off", "on"):
        directory = source / (reuse + "-corpus")
        command = json.loads((directory / "command.json").read_text())
        pieces = baseline.segments((directory / "stdout.txt").read_text(), len(command["items"]))
        for i, item in enumerate(command["items"]):
            case, text = cases[item["case_id"]], pieces[i] or ""
            query = case["query_id"]
            if query in BLOCKED:
                if "[ERROR] Insufficient GPU memory:" not in text or "--- Result ---" in text:
                    raise ValueError("Ожидаемый memory guard отказ не подтверждён: " + query)
                records.append(dict(reuse=reuse, **item, query=query, expected_refusal=True))
                continue
            if "[ERROR]" in text:
                raise ValueError("Неожиданный отказ: " + query)
            columns, rows, count = typed.parse_rows(text)
            record = dict(reuse=reuse, **item, query=query, query_id=query, id=query + "__s" + str(case["statement_index"]),
                          columns=columns, rows=[list(r) for r in rows], row_count=count)
            if query in projection.SQL:
                record["scope"] = "projection-pending"
            elif query in native.QUERIES:
                want = reference["sql"][query]
                if count != len(want) or Counter(native.canonical(query, columns, rows)) != Counter(map(tuple, want)):
                    raise ValueError("Независимый SSB ответ не совпал: " + query)
                record["scope"] = "ssb-complete"
            elif query in tables:
                if count != 1 or rows != [(reference["row_counts"][tables[query]],)]:
                    raise ValueError("Число исходных строк не совпало")
                record["scope"] = "table-count"
            elif query in complete or record["id"] in complete:
                error = audit.compare(record, complete[query if query in complete else record["id"]])
                if error:
                    raise ValueError(query + ": " + error)
                record["scope"] = "complete"
            elif query in constants or record["id"] in constants:
                value = constants[query if query in constants else record["id"]]
                if count != fact_count or any(row != (value,) for row in rows):
                    raise ValueError("Неверные Boolean или полный count")
                record["scope"] = "constant-and-count"
            else:
                kind = "ddate" if query == "proj_05_select_star_small_dimension" else "same-nation"
                if query not in ("proj_05_select_star_small_dimension", "stress_02_wide_star_customer_supplier"):
                    raise ValueError("Нет независимого oracle: " + query)
                if count != counts[kind]:
                    raise ValueError("Неверное полное число широких строк")
                physical.rows(record, kind)
                record["scope"] = "wide-count-and-visible-payload"
            metric = timing.parse_metrics(text)
            zero = all(metric.get("module_" + key + "_calls") == 0 for key in baseline.EVENTS)
            if item["trial"] and not zero:
                raise ValueError("Непосредственный повтор готовил модули")
            record.update(correct=True, zero_module_work=zero)
            records.append(record)
        parameters = {c["id"]: c for c in json.loads((source / "parameters.json").read_text())}
        directory = source / (reuse + "-parameters")
        command = json.loads((directory / "command.json").read_text())
        pieces = baseline.segments((directory / "stdout.txt").read_text(), len(command["items"]))
        for i, item in enumerate(command["items"]):
            case, text = parameters[item["case_id"]], pieces[i] or ""
            if case["id"] == "having-hidden":
                if "[ERROR] HAVING aggregate expression must also appear in SELECT list" not in text or "--- Result ---" in text:
                    raise ValueError("Ожидаемый hidden-SUM отказ не подтверждён")
                parameter_records.append(dict(reuse=reuse, id=case["id"], expected_refusal=True))
                continue
            if "[ERROR]" in text:
                raise ValueError("Неожиданный parameter отказ")
            _, rows, count = typed.parse_rows(text)
            want = expected[case["id"].removeprefix("memory-")] if case["id"].startswith("memory-") else case["expected"]
            if count != len(want["rows"]) or Counter(rows) != Counter(map(tuple, want["rows"])):
                raise ValueError("Независимый parameter ответ не совпал")
            metric = timing.parse_metrics(text)
            zero = all(metric.get("module_" + key + "_calls") == 0 for key in baseline.EVENTS)
            if case["ready"] and not zero:
                raise ValueError("Совместимая смена параметров вызвала S1")
            parameter_records.append(dict(reuse=reuse, id=case["id"], correct=True, ready=case["ready"], zero_module_work=zero))
        tiny = baseline.load("hm_tiny_checker", "test/pcuda_stage7_text/validate_gpu.py")
        items = json.loads((source / "tiny-cases.json").read_text())
        text = (source / (reuse + "-tiny") / "stdout.txt").read_text()
        blocks = re.findall(r"^__TEXT_BEGIN__ (.*?)\n(.*?)^__TEXT_END__$", text, re.M | re.S)
        if len(blocks) != len(items):
            raise ValueError("Неполный малый Text пример")
        database = tiny.fixture()
        for i, item in enumerate(items):
            if blocks[i][0] != item["sql"]:
                raise ValueError("Малый SQL не совпал")
            tiny_records.append(dict(reuse=reuse, index=i, **tiny.check(item, blocks[i][1], database)))
        database.close()
    oracle = projection.ProjectionOracle(physical.arrays)
    for query in projection.SQL:
        case = next(c for c in cases.values() if c["query_id"] == query)
        wanted = projection.ExpectedProjection(oracle, query, case["sql"])
        for record in records:
            if record["query"] == query:
                wanted.check_window(record)
                record["scope"] = "projection-visible-and-count"
        del wanted
    report = dict(success=True, corpus_attempts=len(records),
        correct_answers=sum(r.get("correct", False) for r in records),
        expected_memory_refusals=sum(r.get("expected_refusal", False) for r in records),
        ssb_answers=sum(r.get("scope") == "ssb-complete" for r in records),
        ready_without_module_work=sum(r.get("trial", 0) > 0 and r.get("zero_module_work", False) for r in records),
        parameter_answers=sum(r.get("correct", False) for r in parameter_records),
        expected_parameter_refusals=sum(r.get("expected_refusal", False) for r in parameter_records),
        parameter_transitions_without_module_work=sum(r.get("ready", False) and r.get("zero_module_work", False) for r in parameter_records),
        tiny_checks=len(tiny_records), having_fixture_processes=2,
        scope="Точные малые ответы, полные counts и все видимые ячейки; новые полные большие ответы здесь не экспортировались. Два ожидаемых memory-отказа не являются успехом SQL. Не аппаратная проверка A100.")
    for name, value in (("records", records), ("parameters", parameter_records), ("tiny", tiny_records), ("report", report)):
        baseline.write_json(output / (name + ".json"), value)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
