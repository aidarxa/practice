#!/usr/bin/env python3
"""Разбор только завершённой контрольной серии, без повторных GPU-запусков."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics
from collect_checks import baseline


def distribution(values):
    return dict(median=statistics.median(values), minimum=min(values), maximum=max(values), values=values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if not (source / "collection-complete.json").is_file():
        raise ValueError("Разбор во время измерений запрещён")
    output.mkdir()
    series = json.loads((source / "series.json").read_text())
    records, processes, traces = [], [], []
    groups = defaultdict(list)
    expected_groups = Counter((job["query"], job["variant"], job["mode"], job["traces"])
                              for job in series["jobs"])
    for directory in sorted((source / "processes").iterdir()):
        if not directory.is_dir():
            continue
        command = json.loads((directory / "command.json").read_text())
        job = command["job"]
        native = baseline.read_time(directory / "native.time.json")
        observer = json.loads((directory / "first-result.json").read_text())
        rows = []
        for trial in range(series["trials"]):
            metric = json.loads((directory / "result" / (str(trial) + ".json")).read_text())
            if metric["timing_model"] not in series["timing_models"]:
                raise ValueError("Неизвестные границы измерения")
            for name, value in metric.items():
                if name.endswith("_ms") and (not math.isfinite(value) or value < 0):
                    raise ValueError("Неверное время: " + name)
            if trial and any(metric[key] for key in baseline.EVENTS):
                raise ValueError("Повтор готовил или загружал модули")
            if job["mode"] == "full" and metric["logical_rows"] != metric["copied_rows"]:
                raise ValueError("Вместо полного ответа скопировано окно")
            rows.append(metric)
            records.append(dict(directory=directory.name, **job, trial=trial, metrics=metric))
        if len(list((directory / "result").glob("*.json"))) != series["trials"]:
            raise ValueError("Неожиданные файлы ответов")
        interval_names = [name for name in rows[0] if name.endswith("_ms")]
        for phase, selection in (("first", rows[:1]), ("repeat", rows[1:])):
            point = {name: statistics.median(row[name] for row in selection) for name in interval_names}
            point.update(block=job["block"], directory=directory.name)
            groups[(job["query"], job["variant"], job["mode"], job["traces"], phase)].append(point)
        processes.append(dict(directory=directory.name, **job, native=native, observer=observer,
                              startup={k: rows[0][k] for k in ("startup_ms", "data_load_ms", "main_to_first_result_ms")}))
        for path in (directory / "modules").rglob("*.json"):
            if path.name.endswith((".clang.json", ".lld.json")):
                traces.append(dict(path=str(path.relative_to(source)), **job, summary_ms=baseline.trace_summary(path)))
    aggregates = []
    for (query, variant, mode, traced, phase), points in sorted(groups.items()):
        if len(points) != expected_groups[(query, variant, mode, traced)]:
            raise ValueError("Не хватает независимых процессов в ячейке матрицы")
        points.sort(key=lambda p: p["block"])
        aggregates.append(dict(query=query, variant=variant, mode=mode, traces=traced, phase=phase,
            processes=len(points), metrics={name: distribution([p[name] for p in points])
                                           for name in points[0] if name.endswith("_ms")}))
    report = dict(processes=len(processes), results=len(records),
        warm_without_module_work=sum(r["trial"] > 0 for r in records),
        clang_traces=sum(t["path"].endswith(".clang.json") for t in traces),
        lld_traces=sum(t["path"].endswith(".lld.json") for t in traces),
        correctness="Отдельные проверки полного payload; измеритель не сверяет ячейки внутри процесса.",
        scope="Не более трёх процессов на условие; repeat — медианы по восьми повторам каждого процесса. Прерванный процесс сохранён отдельно, не заменён четвёртым.",
        omitted=series.get("omitted", []),
        success=len(processes) == series["expected_processes"] and len(records) == series["expected_results"])
    if not report["success"]:
        raise ValueError("Серия неполная")
    for name, value in (("records", records), ("processes", processes), ("traces", traces),
                        ("aggregates", aggregates), ("report", report)):
        baseline.write_json(output / (name + ".json"), value)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
