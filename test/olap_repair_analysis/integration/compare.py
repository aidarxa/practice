#!/usr/bin/env python3
"""Сводки разных завершённых серий: предыдущий отдельный H/M и основной движок."""
import argparse
from collections import Counter
import importlib.util
import hashlib
import json
from pathlib import Path
import statistics

spec = importlib.util.spec_from_file_location("integrated_runner", Path(__file__).with_name("run.py"))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def normalized_sources(directory):
    result = Counter()
    for path in directory.rglob("*.cpp"):
        # Replace only this file's embedded module identity, not SQL or GPU code.
        identity = path.stem
        if len(identity) != 64 or any(ch not in "0123456789abcdef" for ch in identity):
            raise ValueError("Неизвестный формат имени модуля")
        code = path.read_text().replace(identity, "@module_identity@")
        result[hashlib.sha256(code.encode()).hexdigest()] += 1
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    output.mkdir()
    baseline = runner.baseline
    previous = runner.ROOT / "build/olap-repair-analysis/hm-only-20261206-v1"
    old = json.loads((previous / "series-analysis-v1/aggregates.json").read_text())
    new = json.loads((run / "series-analysis-v1/aggregates.json").read_text())
    lookup = {(r["query"], r["variant"], r["traces"], r["phase"]): r for r in old + new}
    series = json.loads((run / "series-v1/series.json").read_text())
    comparisons = []
    for case in series["cases"]:
        query = case["query_id"]
        phases = {}
        for phase in ("first", "repeat"):
            before = lookup[query, "hm-only", False, phase]
            after = lookup[query, "integrated", False, phase]
            phases[phase] = {key: dict(before=before["metrics"][key], after=after["metrics"][key])
                             for key in ("summary_ms", "execute_ms", "fetch_ms")}
        a = previous / "series-v1/processes" / ("b00-" + case["id"] + "-hm-only-window-plain/modules")
        b = run / "series-v1/processes" / ("b00-" + case["id"] + "-integrated-window-plain/modules")
        left = Counter(baseline.sha(path) for path in a.rglob("*.cpp"))
        right = Counter(baseline.sha(path) for path in b.rglob("*.cpp"))
        if not left or not right:
            raise ValueError("Не найдены исходники сравниваемых модулей")
        comparisons.append(dict(query=query, phases=phases, module_sources_byte_equal=left == right,
                                sources_equal_without_module_identity=normalized_sources(a) == normalized_sources(b),
                                before_modules=sum(left.values()), after_modules=sum(right.values())))
        print(query, "; summary first", round(phases["first"]["summary_ms"]["before"]["median"], 3),
              "→", round(phases["first"]["summary_ms"]["after"]["median"], 3),
              "; warm", round(phases["repeat"]["summary_ms"]["before"]["median"], 3),
              "→", round(phases["repeat"]["summary_ms"]["after"]["median"], 3),
              "; execute warm", round(phases["repeat"]["execute_ms"]["before"]["median"], 3),
              "→", round(phases["repeat"]["execute_ms"]["after"]["median"], 3),
              "; raw source equal", left == right,
              "; except module identity", comparisons[-1]["sources_equal_without_module_identity"])
    processes = json.loads((run / "series-analysis-v1/processes.json").read_text())
    startup = []
    for case in series["cases"]:
        for traces in (False, True):
            rows = [r for r in processes if r["query"] == case["query_id"] and r["traces"] == traces]
            values = [r["observer"]["process_start_to_first_result_ms"] for r in rows]
            startup.append(dict(query=case["query_id"], traces=traces,
                                median=statistics.median(values), minimum=min(values), maximum=max(values), values=values))
    baseline.write_json(output / "report.json", dict(
        comparisons=comparisons, startup=startup,
        scope="Те же SQL/native SF10/устройство/reuse/окно, разные серии и host binaries. Старый bench печатал double, нынешний CLI — 0,001 мс. Это не парный причинный замер и не доказательство общего ускорения."))


if __name__ == "__main__":
    main()
