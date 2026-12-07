#!/usr/bin/env python3
"""Независимая сверка завершённых проверок; не запускать во время замеров."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "olap_bench/tools"))
import cold_baseline as baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run, source = args.run.resolve(), args.source.resolve()
    if not (source / "collection-complete.json").is_file():
        raise ValueError("Проверки ещё не закончены")
    args.output.mkdir()
    cases = {c["id"]: c for c in json.loads((source / "parameters.json").read_text())}
    memory = json.loads((ROOT / "build/olap-repair-analysis/memory-20261205-v1/parameters-v1/expected.json").read_text())
    reference = json.loads((run / "validation-v1/reference.json").read_text())
    rows_parser = baseline.load("repair_contract_rows", "test/pcuda_stage1/validate_cli.py")
    timing = baseline.load("repair_contract_timing", "olap_bench/tools/run_olap_bench.py")
    records, checks, manual = [], [], []
    for reuse in ("off", "on"):
        directory = source / (reuse + "-parameters")
        command = json.loads((directory / "command.json").read_text())
        text = (directory / "stdout.txt").read_text()
        errors = [line for line in (directory / "stderr.txt").read_text().splitlines() if "[ERROR]" in line]
        if errors != ["[ERROR] HAVING aggregate expression must also appear in SELECT list"]:
            raise ValueError("Неожиданные SQL-ошибки сессии: " + repr(errors))
        pieces = baseline.segments(text, len(command["items"]))
        for i, item in enumerate(command["items"]):
            case = cases[item["case_id"]]
            piece = pieces[i] or ""
            if case["id"] == "having-hidden":
                if "--- Result ---" in piece or "Generated execute time" in piece:
                    raise ValueError("Скрытая SUM должна штатно отказывать")
                records.append(dict(reuse=reuse, id=case["id"], expected_refusal=True))
                continue
            if "[ERROR]" in piece:
                raise ValueError("Неожиданный отказ: " + case["id"])
            columns, rows, count = rows_parser.parse_rows(piece)
            expected = memory[case["id"].removeprefix("memory-")] if case["id"].startswith("memory-") else case["expected"]
            if count != len(expected["rows"]) or Counter(rows) != Counter(map(tuple, expected["rows"])):
                raise ValueError("Независимое ожидание не совпало: " + case["id"])
            metrics = timing.parse_metrics(piece)
            zero = all(metrics.get("module_" + key + "_calls") == 0 for key in baseline.EVENTS)
            if case["ready"] and not zero:
                raise ValueError("Совместимая смена параметров вызвала подготовку модулей")
            records.append(dict(reuse=reuse, id=case["id"], correct=True, rows=count,
                                ready=case["ready"], zero_module_work=zero))
        for directory in sorted(source.glob(reuse + "-*checks*")):
            if json.loads((directory / "exit.json").read_text())["returncode"]:
                raise ValueError("Контрактный тест не прошёл")
            checks.append(dict(directory=str(directory), passed=True,
                               stdout=(directory / "stdout.txt").read_text()))
        for directory in sorted(source.glob(reuse + "-fetch-*")):
            if json.loads((directory / "exit.json").read_text())["returncode"]:
                raise ValueError("Проверка времени жизни не прошла")
            checks.append(dict(directory=str(directory), passed=True,
                               stdout=(directory / "stdout.txt").read_text()))
    for directory in sorted(source.glob("manual-*")):
        query = directory.name.removeprefix("manual-")
        text = (directory / "stdout.txt").read_text()
        blocks = re.findall(r"__SSB_RESULT_BEGIN__\n(.*?)__SSB_RESULT_END__", text, re.S)
        if len(blocks) != 2:
            raise ValueError("Нет двух ручных SSB-ответов")
        for i, block in enumerate(blocks):
            rows = [json.loads(line) for line in block.splitlines() if line.strip()]
            if Counter(map(tuple, rows)) != Counter(map(tuple, reference["manual"][query])):
                raise ValueError("Ручной SSB не совпал: " + query)
            manual.append(dict(query=query, repeat=i, correct=True))
    report = dict(success=True, parameter_answers=sum(r.get("correct", False) for r in records),
                  expected_refusals=sum(r.get("expected_refusal", False) for r in records),
                  parameter_transitions_without_module_work=sum(r.get("ready", False) and
                                                               r.get("zero_module_work", False) for r in records),
                  gpu_fixture_processes=len(checks), manual_answers=len(manual))
    for name, value in (("records", records), ("gpu-checks", checks), ("manual", manual), ("report", report)):
        baseline.write_json(args.output / (name + ".json"), value)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
