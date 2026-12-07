#!/usr/bin/env python3
"""Отдельная H1+M1/RID32 серия без R1; Python только организует процессы."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "test/olap_repair_analysis/combined"))
from collect_checks import baseline, environment as previous_environment, invoke
from series import SSB, HAVING

PREVIOUS = ROOT / "build/olap-repair-analysis/combined-20261206-v1"
BLOCKED = ("proj_join_02_star_customer", "stress_01_wide_star_customer")
MEASURED = SSB + HAVING + ("custom2", "custom4", "stress_02_wide_star_customer_supplier")


def schedule(cases, blocks):
    if not 1 <= blocks <= 3:
        raise ValueError("Разрешено не более трёх процессов на условие и traces-режим")
    for block in range(blocks):
        order = cases[(block * 3) % len(cases):] + cases[:(block * 3) % len(cases)]
        for case in order:
            for traces in ((False, True) if block % 2 == 0 else (True, False)):
                yield dict(block=block, case_id=case["id"], query=case["query_id"],
                           variant="hm-only", mode="window", traces=traces)


def environment(directory, reuse="on", traces=False):
    env = previous_environment(PREVIOUS, directory, reuse, traces)
    env["CRYSTAL_REPAIR_ROWREFS"] = "off"  # Не только настройка: R1 не слинкован.
    return env


def merged_invoke(*args, **kwargs):
    original = baseline.timed_command
    def merged(*values):
        command = original(*values)
        command[2] = command[2].replace('2>"$errors"', "2>&1")
        return command
    baseline.timed_command = merged
    try:
        return invoke(*args, **kwargs)
    finally:
        baseline.timed_command = original


def checks(run, output):
    output.mkdir()
    cases = [c for c in baseline.manifest_cases(ROOT / "olap_bench/manifest.json")
             if c["status"] in ("current", "current_heavy")]
    baseline.write_json(output / "cases.json", cases)
    parameters = json.loads((PREVIOUS / "contracts-v1/parameters.json").read_text())
    baseline.write_json(output / "parameters.json", parameters)
    tiny = baseline.load("hm_tiny_workload", "test/pcuda_stage7_text/validate_gpu.py")
    items = tiny.workload()
    baseline.write_json(output / "tiny-cases.json", items)
    for reuse in ("off", "on"):
        directory = output / (reuse + "-corpus")
        env = environment(directory, reuse)
        steps, text = baseline.workload(cases, 2, 1000)
        merged_invoke(directory, [str(run / "build/hm_cli")], env, text, items=steps, reuse=reuse)
        directory = output / (reuse + "-parameters")
        env = environment(directory, reuse)
        steps, text = baseline.workload(parameters, 1, 1000)
        merged_invoke(directory, [str(run / "build/hm_cli")], env, text, items=steps, reuse=reuse)
        directory = output / (reuse + "-tiny")
        env = environment(directory, reuse)
        invoke(directory, [str(run / "build/hm_text_checks")], env,
               "\n".join(item["sql"] for item in items) + "\n")
        directory = output / (reuse + "-having")
        env = environment(directory, reuse)
        invoke(directory, [str(run / "build/hm_having_checks")], env)
    baseline.write_json(output / "collection-complete.json", dict(
        processes=8, corpus_attempts=len(cases) * 4, expected_corpus_refusals=len(BLOCKED) * 4))


def collect(run, output, blocks, trials, inputs):
    if trials < 2:
        raise ValueError("Нужно первое исполнение и повторы")
    output.mkdir()
    (output / "processes").mkdir()
    (output / "sql").mkdir()
    cases = [c for c in baseline.manifest_cases(ROOT / "olap_bench/manifest.json")
             if c["query_id"] in MEASURED]
    if len(cases) != 18:
        raise ValueError("Изменился выбранный набор 18 работающих SQL")
    protected = json.loads(inputs.read_text())
    baseline.ensure_pristine_inputs({"protected_sha256": protected})
    for case in cases:
        (output / "sql" / (case["id"] + ".sql")).write_text(case["sql"])
    jobs = list(schedule(cases, blocks))
    baseline.write_json(output / "series.json", dict(
        blocks=blocks, trials=trials, cases=cases, jobs=jobs, reuse="on", rowrefs_linked=False,
        expected_processes=len(jobs), expected_results=len(jobs) * trials,
        timing_models=["pcuda-modules-v1"],
        caches="Новый appdb на процесс, сохранён внутри повторов; OS/HIP caches не очищались.",
        scope="Только H1+M1/RID32; прежний DatabaseInstance и fetch; окно 1000 строк, не SQL LIMIT.",
        missing_control="Прежние H1-only/HMR серии — контекст, не строго парный новый контроль. Две CUSTOMER/AMERICA формы отказали отдельно и в performance не входят."))
    observer = ROOT / "build/pcuda-release/pcuda_acceptance_first_result"
    for job in jobs:
        if (output / "STOP").exists() or shutil.disk_usage(output).free < 3 * 1024**3:
            raise RuntimeError("Безопасная остановка перед следующим процессом")
        name = f"b{job['block']:02d}-{job['case_id']}-hm-only-window-{'trace' if job['traces'] else 'plain'}"
        directory = output / "processes" / name
        env = environment(directory, traces=job["traces"])
        argv = [str(observer), str(directory / "first-result.json"), str(run / "build/hm_bench"),
                str(output / "sql" / (job["case_id"] + ".sql")), str(directory / "result"),
                "window", str(trials)]
        before = baseline.native_snapshot()
        invoke(directory, argv, env, job=job)
        baseline.write_json(directory / "state.json", dict(before=before, after=baseline.native_snapshot()))
    baseline.ensure_pristine_inputs({"protected_sha256": protected})
    baseline.write_json(output / "collection-complete.json", dict(
        processes=len(jobs), results=len(jobs) * trials, finished_utc=datetime.now(timezone.utc).isoformat()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("checks", "series"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blocks", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--trials", type=int, default=9)
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args()
    if args.action == "checks":
        checks(args.run.resolve(), args.output.resolve())
    else:
        if args.inputs is None:
            raise ValueError("Нужен снимок --inputs")
        collect(args.run.resolve(), args.output.resolve(), args.blocks, args.trials, args.inputs.resolve())


if __name__ == "__main__":
    main()
