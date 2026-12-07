#!/usr/bin/env python3
"""Независимая сверка общей сессии, отказа страницы и повторного запроса."""
import argparse
from collections import Counter
import json
from pathlib import Path
from collect_checks import ROOT, baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if not (source / "collection-complete.json").is_file():
        raise ValueError("Сбор не окончен")
    output.mkdir()
    audit = baseline.load("repair_retry_physical", "olap_bench/tools/audit_cold_baseline.py")
    physical = audit.PhysicalOracle(ROOT / "data/ssb/sf10")
    complete, _, _ = audit.physical_expectations(physical)
    expected = json.loads((ROOT / "build/olap-repair-analysis/memory-20261205-v1/parameters-v1/expected.json").read_text())
    counts = {kind: physical.count(kind) for kind in ("customer-region", "same-nation")}
    cases = {c["id"]: c for c in json.loads((source / "cases.json").read_text())}
    typed = baseline.load("repair_retry_rows", "test/pcuda_stage1/validate_cli.py")
    timing = baseline.load("repair_retry_timing", "olap_bench/tools/run_olap_bench.py")
    records, ledgers = [], []
    for mode in ("control", "failed-page"):
        directory = source / mode
        command = json.loads((directory / "command.json").read_text())
        pieces = baseline.segments((directory / "stdout.txt").read_text(), len(command["items"]))
        events = [json.loads(line) for line in (directory / "allocations.jsonl").read_text().splitlines()]
        final = events[-1]
        if final["owners"] or final["device_live"] or final["pinned_live"]:
            raise ValueError("Остались видимые владельцы PCUDA")
        injected = [e for e in events if e["injected"]]
        if len(injected) != (mode == "failed-page"):
            raise ValueError("Неверное число синтетических отказов")
        ledgers.append(dict(mode=mode, final=final, injected=injected))
        for i, item in enumerate(command["items"]):
            case, text = cases[item["case_id"]], pieces[i] or ""
            if mode == "failed-page" and i == 0:
                if "--- Result ---" in text or "[ERROR]" not in text or "pcudaErrorMemoryAllocation" not in text:
                    raise ValueError("Отказ опубликовал частичный ответ либо не произошёл")
                records.append(dict(mode=mode, **item, expected_refusal=True))
                continue
            if "[ERROR]" in text:
                raise ValueError("Неожиданный отказ SQL")
            columns, rows, count = typed.parse_rows(text)
            query = case["query_id"]
            record = dict(mode=mode, **item, columns=columns, rows=rows, row_count=count)
            if query in ("custom2", "custom4"):
                want = expected[query + "-original"]["rows"]
                if count != len(want) or Counter(rows) != Counter(map(tuple, want)):
                    raise ValueError("Неправильная сумма")
            elif query == "having_01_sum_threshold":
                error = audit.compare(record, complete[query])
                if error:
                    raise ValueError(error)
            elif query == "health_01_count_lineorder":
                if count != 1 or rows != [(len(physical.arrays["lo_orderkey"]),)]:
                    raise ValueError("Неправильный COUNT после смены запроса")
            else:
                kind = "same-nation" if query == "stress_02_wide_star_customer_supplier" else "customer-region"
                if count != counts[kind]:
                    raise ValueError("Неправильное полное число строк")
                physical.rows(record, kind)
            metrics = timing.parse_metrics(text)
            ready = item["trial"] > 0 or case["id"] == "customer-return--s0"
            zero = all(metrics.get("module_" + key + "_calls") == 0 for key in baseline.EVENTS)
            if ready and not zero:
                raise ValueError("Повтор/возврат готовил модули")
            records.append(dict(record, correct=True, ready=ready, zero_module_work=zero))
    report = dict(success=True, correct_answers=sum(r.get("correct", False) for r in records),
        expected_refusals=sum(r.get("expected_refusal", False) for r in records),
        ready_without_module_work=sum(r.get("ready", False) and r.get("zero_module_work", False) for r in records),
        ledgers=ledgers,
        scope="Точные малые ответы; у широких полный count и все видимые ячейки. Полный payload проверяется отдельно. Public PCUDA peaks — не аппаратный пик; async GPU crash не проверен.")
    baseline.write_json(output / "records.json", records)
    baseline.write_json(output / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
