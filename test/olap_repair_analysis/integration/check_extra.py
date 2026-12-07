#!/usr/bin/env python3
"""Независимая сверка завершённых дополнительных проверок; без GPU-запусков."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("integrated_runner", Path(__file__).with_name("run.py"))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run, source, output = args.run.resolve(), args.source.resolve(), args.output.resolve()
    if not (source / "collection-complete.json").is_file():
        raise ValueError("Сбор ещё не окончен")
    output.mkdir()
    baseline = runner.baseline
    wide = baseline.load("integrated_full_oracle", "test/olap_repair_analysis/combined/check_wide.py")
    physical = wide.Physical(runner.ROOT / "data/ssb/sf10", "same-nation")
    records, owners, manual = [], [], []
    for reuse in ("off", "on"):
        directory = source / (reuse + "-full/result")
        for repeat in range(2):
            records.append(dict(reuse=reuse, repeat=repeat, **physical.check(directory / str(repeat))))
    audit = baseline.load("integrated_owners_oracle", "olap_bench/tools/audit_cold_baseline.py")
    data = audit.PhysicalOracle(runner.ROOT / "data/ssb/sf10")
    complete, _, _ = audit.physical_expectations(data)
    expected = json.loads((runner.ROOT / "build/olap-repair-analysis/memory-20261205-v1/parameters-v1/expected.json").read_text())
    cases = {case["id"]: case for case in json.loads((source / "cases.json").read_text())}
    typed = baseline.load("integrated_rows", "test/pcuda_stage1/validate_cli.py")
    timing = baseline.load("integrated_timing", "olap_bench/tools/run_olap_bench.py")
    answers = []
    for reuse in ("off", "on"):
        directory = source / (reuse + "-owners")
        command = json.loads((directory / "command.json").read_text())
        pieces = baseline.segments((directory / "stdout.txt").read_text(), len(command["items"]))
        events = [json.loads(line) for line in (directory / "allocations.jsonl").read_text().splitlines()]
        final = events[-1]
        if final["owners"] or final["device_live"] or final["pinned_live"] or any(e["injected"] for e in events):
            raise ValueError("Неожиданный владелец или синтетический отказ")
        owners.append(dict(reuse=reuse, final=final,
                           visible_device_peak=max(e["device_peak"] for e in events),
                           visible_pinned_peak=max(e["pinned_peak"] for e in events)))
        for index, item in enumerate(command["items"]):
            text = pieces[index] or ""
            query = cases[item["case_id"]]["query_id"]
            if query in runner.previous.BLOCKED:
                if "[ERROR] Insufficient GPU memory:" not in text or "--- Result ---" in text:
                    raise ValueError("Ожидаемый отказ не подтверждён")
                answers.append(dict(reuse=reuse, **item, expected_refusal=True))
                continue
            if "[ERROR]" in text:
                raise ValueError("Неожиданный отказ общей сессии")
            columns, rows, count = typed.parse_rows(text)
            actual = dict(columns=columns, rows=rows, row_count=count)
            if query in ("custom2", "custom4"):
                want = expected[query + "-original"]["rows"]
                if count != len(want) or Counter(rows) != Counter(map(tuple, want)):
                    raise ValueError("Неверная сумма")
            elif query == "health_01_count_lineorder":
                if rows != [(len(data.arrays["lo_orderkey"]),)] or count != 1:
                    raise ValueError("Неверный COUNT")
            elif query == "having_01_sum_threshold":
                error = audit.compare(actual, complete[query])
                if error:
                    raise ValueError(error)
            else:
                if query != "stress_02_wide_star_customer_supplier" or count != physical.count:
                    raise ValueError("Неверный полный count")
                data.rows(actual, "same-nation")
            ready = bool(item["trial"]) or item["case_id"] == "custom2-return"
            metric = timing.parse_metrics(text)
            zero = all(metric.get("module_" + key + "_calls") == 0 for key in baseline.EVENTS)
            if ready and not zero:
                raise ValueError("Повтор/возврат готовил модули")
            answers.append(dict(reuse=reuse, **item, correct=True, ready=ready, zero_module_work=zero))
    reference = json.loads((run / "validation-final-v1/reference.json").read_text())
    import re
    for directory in sorted((run / "checks-final-v1").glob("manual-*")):
        query = directory.name.removeprefix("manual-")
        blocks = re.findall(r"__SSB_RESULT_BEGIN__\n(.*?)__SSB_RESULT_END__", (directory / "stdout.txt").read_text(), re.S)
        if len(blocks) != 2:
            raise ValueError("Неполный ручной SSB")
        for repeat, block in enumerate(blocks):
            rows = [json.loads(line) for line in block.splitlines() if line.strip()]
            if Counter(map(tuple, rows)) != Counter(map(tuple, reference["manual"][query])):
                raise ValueError("Ручной SSB не совпал")
            manual.append(dict(query=query, repeat=repeat, correct=True))
    equality = []
    for name in ("off-corpus", "on-corpus", "off-parameters", "on-parameters", "off-tiny", "on-tiny", "off-having", "on-having"):
        before = Counter(baseline.sha(path) for path in (run / "checks-v1" / name / "modules").rglob("*.cpp"))
        after = Counter(baseline.sha(path) for path in (run / "checks-final-v1" / name / "modules").rglob("*.cpp"))
        if before != after:
            raise ValueError("Разделение генератора изменило GPU-исходники: " + name)
        equality.append(dict(condition=name, modules=sum(before.values()), byte_equal=True))
    report = dict(success=True, full_wide_answers=len(records), full_wide_cells=sum(r["cells"] for r in records),
                  owner_session_attempts=len(answers), owner_session_correct=sum(r.get("correct", False) for r in answers),
                  expected_memory_refusals=sum(r.get("expected_refusal", False) for r in answers),
                  ready_without_module_work=sum(r.get("ready", False) and r.get("zero_module_work", False) for r in answers),
                  manual_answers=len(manual), byte_equal_modules=sum(r["modules"] for r in equality),
                  scope="Полный прежний CPU-owned fetch CUSTOMER+SUPPLIER; публичный журнал PCUDA — не аппаратный пик. У общей сессии полные counts и видимые ячейки; не полный payload всех 66.")
    for name, value in (("report", report), ("full", records), ("owners", owners), ("answers", answers),
                        ("manual", manual), ("module-equality", equality)):
        baseline.write_json(output / (name + ".json"), value)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
