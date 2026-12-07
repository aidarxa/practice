#!/usr/bin/env python3
"""Сопоставление завершённых серий; не строго парный эксперимент цены R1."""
import argparse
import json
from pathlib import Path
from run import PREVIOUS, baseline


def module_sources(directory):
    return {path.stem: baseline.sha(path) for path in (directory / "modules").rglob("*.cpp")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.source / "collection-complete.json").is_file():
        raise ValueError("Серия ещё не завершена")
    args.output.mkdir()
    old = json.loads((PREVIOUS / "series-analysis-v1/aggregates.json").read_text())
    new = json.loads((args.analysis / "aggregates.json").read_text())
    lookup = {(row["query"], row["variant"], row["mode"], row["traces"], row["phase"]): row for row in old + new}
    cases = json.loads((args.source / "series.json").read_text())["cases"]
    comparisons = []
    for case in cases:
        query = case["query_id"]
        phases = {}
        for phase in ("first", "repeat"):
            before = lookup[query, "accepted", "window", False, phase]
            after = lookup[query, "hm-only", "window", False, phase]
            phases[phase] = {key: dict(before=before["metrics"][key], after=after["metrics"][key])
                             for key in ("summary_ms", "execute_ms", "fetch_ms")}
        old_directory = PREVIOUS / "series-v2/processes" / ("b00-" + case["id"] + "-accepted-window-plain")
        new_directory = args.source / "processes" / ("b00-" + case["id"] + "-hm-only-window-plain")
        a, b = module_sources(old_directory), module_sources(new_directory)
        comparison = dict(query=query, phases=phases, module_sources_byte_equal=a == b,
                          before_modules=len(a), after_modules=len(b), before_hashes=a, after_hashes=b)
        comparisons.append(comparison)
        print(query, "summary first",
              round(phases["first"]["summary_ms"]["before"]["median"], 3), "→",
              round(phases["first"]["summary_ms"]["after"]["median"], 3), "ms; repeat",
              round(phases["repeat"]["summary_ms"]["before"]["median"], 3), "→",
              round(phases["repeat"]["summary_ms"]["after"]["median"], 3),
              "ms; module sources equal:", a == b, flush=True)
    baseline.write_json(args.output / "report.json", dict(
        comparisons=comparisons,
        scope="Одинаковые SQL/dataset/PCH/device/reuse/window, разные отдельные серии и host-бинарники. Не парный причинный замер цены R1. Полные CUSTOMER/AMERICA ответы без R1 на RX не получены; A100 не проверен."))


if __name__ == "__main__":
    main()
