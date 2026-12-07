#!/usr/bin/env python3
"""Отдельные проверки полного прежнего fetch и публичных владельцев PCUDA; не серия скорости."""
import argparse
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("integrated_runner", Path(__file__).with_name("run.py"))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    output.mkdir()
    baseline = runner.baseline
    cases = baseline.manifest_cases(runner.ROOT / "olap_bench/manifest.json")
    named = {case["query_id"]: case for case in cases}
    memory = ("custom2", "custom4", "proj_join_02_star_customer",
              "stress_01_wide_star_customer", "stress_02_wide_star_customer_supplier")
    sequence = [named[key] for key in memory + ("having_01_sum_threshold", "health_01_count_lineorder")]
    sequence.append(dict(named["custom2"], id="custom2-return"))
    baseline.write_json(output / "cases.json", sequence)
    wide = named["stress_02_wide_star_customer_supplier"]
    sql = output / "wide.sql"
    sql.write_text(wide["sql"])
    for reuse in ("off", "on"):
        directory = output / (reuse + "-owners")
        env = runner.environment(directory, run / "release", reuse)
        env["CRYSTAL_REPAIR_ALLOCATION_LOG"] = str(directory / "allocations.jsonl")
        items, text = baseline.workload(sequence, 2, 1000)
        runner.previous.merged_invoke(directory, [str(run / "checks-build/integrated_observed_cli")],
                                     env, text, items=items)
        directory = output / (reuse + "-full")
        runner.previous.merged_invoke(directory, [str(run / "checks-build/integrated_export"),
            str(sql), str(directory / "result")], runner.environment(directory, run / "release", reuse))
    baseline.write_json(output / "collection-complete.json", dict(
        processes=4, full_wide_answers=4, owner_session_attempts=len(sequence) * 4))


if __name__ == "__main__":
    main()
