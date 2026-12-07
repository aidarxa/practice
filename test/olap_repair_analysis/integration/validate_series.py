#!/usr/bin/env python3
"""После замеров: независимая проверка ответов всех 972 исполнений штатного CLI."""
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
        raise ValueError("Серия ещё не завершена")
    output.mkdir()
    baseline = runner.baseline
    typed = baseline.load("integrated_series_rows", "test/pcuda_stage1/validate_cli.py")
    native = baseline.load("integrated_series_ssb", "test/ssb_native_data/validate.py")
    audit = baseline.load("integrated_series_physical", "olap_bench/tools/audit_cold_baseline.py")
    physical = audit.PhysicalOracle(runner.ROOT / "data/ssb/sf10")
    complete, _, _ = audit.physical_expectations(physical)
    wide_count = physical.count("same-nation")
    reference = json.loads((run / "validation-final-v1/reference.json").read_text())
    custom = json.loads((runner.ROOT / "build/olap-repair-analysis/memory-20261205-v1/parameters-v1/expected.json").read_text())
    for query in ("custom2", "custom4"):
        complete[query] = dict(rows=custom[query + "-original"]["rows"], ordered=False)
    records = []
    for directory in sorted((source / "processes").iterdir()):
        if not directory.is_dir():
            continue
        command = json.loads((directory / "command.json").read_text())
        job = command["job"]
        pieces = baseline.segments((directory / "stdout.txt").read_text(), len(command["items"]))
        for trial in range(9):
            text = pieces[trial] or ""
            if "[ERROR]" in text:
                raise ValueError("Отказ измеренного SQL")
            columns, rows, count = typed.parse_rows(text)
            metric = json.loads((directory / "result" / (str(trial) + ".json")).read_text())
            if count != metric["logical_rows"] or len(rows) != metric["copied_rows"] or len(rows) != min(count, 1000):
                raise ValueError("Не совпали count/размер CPU-окна")
            query = job["query"]
            actual = dict(columns=columns, rows=rows, row_count=count)
            if query in native.QUERIES:
                want = reference["sql"][query]
                if count != len(want) or Counter(native.canonical(query, columns, rows)) != Counter(map(tuple, want)):
                    raise ValueError("Измеренный SSB не совпал с CPU-reference")
                scope = "complete-ssb"
            elif query in complete:
                error = audit.compare(actual, complete[query])
                if error:
                    raise ValueError(error)
                scope = "complete-small"
            else:
                if query != "stress_02_wide_star_customer_supplier" or count != wide_count:
                    raise ValueError("Неизвестный ответ или неверный широкий count")
                physical.rows(actual, "same-nation")
                scope = "wide-count-and-visible-payload"
            records.append(dict(directory=directory.name, trial=trial, query=query,
                                rows=count, copied_rows=len(rows), scope=scope, correct=True))
    if len(records) != 972:
        raise ValueError("Неполная серия")
    baseline.write_json(output / "records.json", records)
    report = dict(success=True, correct_answers=len(records),
                  complete_ssb_answers=sum(r["scope"] == "complete-ssb" for r in records),
                  complete_small_answers=sum(r["scope"] == "complete-small" for r in records),
                  wide_answers=sum(r["scope"] == "wide-count-and-visible-payload" for r in records),
                  scope="Сверка после всех измерений. У широких полный count и все запрошенные 1000 строк, не полный payload.")
    baseline.write_json(output / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
