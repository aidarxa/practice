#!/usr/bin/env python3
"""Контролируемый отказ первой порции по свежему журналу, не серия скорости."""
import argparse
import json
from pathlib import Path
from collect_checks import ROOT, baseline, environment, invoke


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    output.mkdir()
    lookup = {c["query_id"]: c for c in baseline.manifest_cases(ROOT / "olap_bench/manifest.json")}
    names = ("proj_join_02_star_customer", "having_01_sum_threshold", "custom2", "custom4",
             "stress_01_wide_star_customer", "stress_02_wide_star_customer_supplier",
             "health_01_count_lineorder")
    cases = [lookup[name] for name in names]
    cases.append(dict(lookup[names[0]], id="customer-return--s0"))
    baseline.write_json(output / "cases.json", cases)
    items, text = baseline.workload(cases, 2, 1000)
    attempt = None
    for mode in ("control", "failed-page"):
        directory = output / mode
        env = environment(run, directory, "on")
        env["CRYSTAL_REPAIR_ALLOCATION_LOG"] = str(directory / "allocations.jsonl")
        if attempt:
            env["CRYSTAL_REPAIR_FAIL_DEVICE_ATTEMPT"] = str(attempt)
        # stderr объединяется до запуска, чтобы ошибка осталась в своём SQL-сегменте.
        original = baseline.timed_command
        def combined_errors(*args):
            command = original(*args)
            command[2] = command[2].replace('2>"$errors"', "2>&1")
            return command
        baseline.timed_command = combined_errors
        try:
            invoke(directory, [str(run / "build/repair_set_observed_cli")], env, text, items=items)
        finally:
            baseline.timed_command = original
        if mode == "control":
            events = [json.loads(line) for line in (directory / "allocations.jsonl").read_text().splitlines()]
            page = next(e for e in events if e["event"] == "allocate" and e["kind"] == "device" and e["bytes"] == 12000)
            attempt = page["device_attempt"]
            baseline.write_json(output / "chosen-failure.json", dict(
                attempt=attempt, event=page,
                reason="Первая value-страница Int64: 1000 строк, HWM 1,5 ×8000 =12000 bytes. Номер из нового control, не перенесён из прежнего R1."))
    baseline.write_json(output / "collection-complete.json", dict(processes=2, attempts=len(items) * 2))


if __name__ == "__main__":
    main()
