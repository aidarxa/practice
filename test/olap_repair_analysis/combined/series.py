#!/usr/bin/env python3
"""Контрольные замеры связки: сбор отдельно от разбора; Python не таймер."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from collect_checks import ROOT, baseline, environment, invoke

SSB = ("q11", "q12", "q13", "q21", "q22", "q23", "q31", "q32", "q33", "q34", "q41", "q42", "q43")
HAVING = ("having_01_sum_threshold", "alias_02_table_column_aliases")
MEMORY = ("custom2", "custom4", "proj_join_02_star_customer",
          "stress_01_wide_star_customer", "stress_02_wide_star_customer_supplier")


def schedule(cases, blocks):
    if not 1 <= blocks <= 3:
        raise ValueError("Разрешено не более трёх процессов на каждое условие и режим traces")
    for block in range(blocks):
        order = cases[(block * 3) % len(cases):] + cases[:(block * 3) % len(cases)]
        for case in order:
            variants = ["accepted"] + ([] if case["query_id"] in MEMORY else ["h1-control"])
            if block % 2:
                variants.reverse()
            for variant in variants:
                modes = ["window", "full"] if case["query_id"] in MEMORY[2:] else ["window"]
                if variant == "h1-control":
                    modes = ["window"]
                if block % 2:
                    modes.reverse()
                for mode in modes:
                    for traces in ((False, True) if block % 2 == 0 else (True, False)):
                        yield dict(block=block, case_id=case["id"], query=case["query_id"],
                                   variant=variant, mode=mode, traces=traces)

def process_name(job):
    return f"b{job['block']:02d}-{job['case_id']}-{job['variant']}-{job['mode']}-{'trace' if job['traces'] else 'plain'}"


def completed(directory, trials):
    status = directory / "exit.json"
    return (status.is_file() and json.loads(status.read_text())["returncode"] == 0 and
            (directory / "first-result.json").is_file() and
            len(list((directory / "result").glob("*.json"))) == trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blocks", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--trials", type=int, default=9)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args()
    if args.blocks < 1 or args.trials < 2:
        raise ValueError("Нужны положительные blocks и первое исполнение с повторами")
    run, output = args.run.resolve(), args.output.resolve()
    output.mkdir()
    (output / "processes").mkdir()
    (output / "sql").mkdir()
    cases = [c for c in baseline.manifest_cases(ROOT / "olap_bench/manifest.json")
             if c["query_id"] in SSB + HAVING + MEMORY]
    if len(cases) != 20:
        raise ValueError("Изменился выбранный набор 20 SQL")
    lookup = {c["id"]: c for c in cases}
    for case in cases:
        (output / "sql" / (case["id"] + ".sql")).write_text(case["sql"])
    inputs = args.inputs or run / "series-inputs-v1/hashes.json"
    protected = json.loads(inputs.read_text())
    baseline.ensure_pristine_inputs({"protected_sha256": protected})
    matrix = list(schedule(cases, args.blocks))
    jobs, omitted, reused = [], [], []
    for job in matrix:
        previous = args.previous.resolve() / "processes" / process_name(job) if args.previous else None
        if previous and previous.exists():
            if not completed(previous, args.trials):
                omitted.append(dict(job, source=str(previous),
                                    reason="Прерванный процесс занимает слот; дополнительного запуска нет."))
                continue
            (output / "processes" / process_name(job)).symlink_to(previous, target_is_directory=True)
            reused.append(process_name(job))
        jobs.append(job)
    baseline.write_json(output / "series.json", dict(
        blocks=args.blocks, trials=args.trials, cases=cases, jobs=jobs, reuse="on",
        matrix_jobs=matrix, reused=reused, omitted=omitted,
        maximum_attempted_processes=len(matrix), new_processes=len(jobs) - len(reused),
        expected_processes=len(jobs), expected_results=len(jobs) * args.trials,
        timing_models=["pcuda-modules-v1", "repair-rowrefs-v1"],
        caches="Новый appdb на процесс, сохранён внутри повторов; OS/HIP caches не очищались.",
        scope="20 accepted window, 15 H1-only controls, 3 accepted full; на блок по 2 plain/traced процесса.",
        missing_control="Пять memory-форм исходно отказывают; время отказа не считается скоростью правильного ответа."))
    observer = ROOT / "build/pcuda-release/pcuda_acceptance_first_result"
    for job in jobs:
        if process_name(job) in reused:
            continue
        if (output / "STOP").exists() or shutil.disk_usage(output).free < 3 * 1024**3:
            raise RuntimeError("Безопасная остановка перед следующим процессом")
        name = process_name(job)
        directory = output / "processes" / name
        env = environment(run, directory, "on", job["traces"])
        if job["variant"] == "h1-control":
            env.update(CRYSTAL_REPAIR_MEMORY_VARIANT="original", CRYSTAL_REPAIR_ROWREFS="off")
        argv = [str(observer), str(directory / "first-result.json"), str(run / "build/repair_set_bench"),
                str(output / "sql" / (job["case_id"] + ".sql")), str(directory / "result"),
                job["mode"], str(args.trials)]
        before = baseline.native_snapshot()
        invoke(directory, argv, env, job=job)
        baseline.write_json(directory / "state.json", dict(before=before, after=baseline.native_snapshot()))
    baseline.ensure_pristine_inputs({"protected_sha256": protected})
    baseline.write_json(output / "collection-complete.json", dict(
        processes=len(jobs), results=len(jobs) * args.trials, finished_utc=datetime.now(timezone.utc).isoformat()))


if __name__ == "__main__":
    main()
