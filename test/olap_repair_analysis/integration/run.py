#!/usr/bin/env python3
"""Основной db_cli после переноса: сбор отдельно от разбора; Python не измеряет время."""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "olap_bench/tools"))
import cold_baseline as baseline
previous = baseline.load("integration_previous_runner", "test/olap_repair_analysis/hm_only/run.py")


def environment(directory, build, reuse="on", traces=False):
    env = previous.environment(directory, reuse, traces)
    for key in list(env):
        if key.startswith("CRYSTAL_REPAIR_"):
            del env[key]
    # PCH is prepared before the series, never during SQL execution.
    manifest = build / "pcuda-jit/toolchain.manifest"
    config = directory / "crystal.conf"
    values = dict(line.split("=", 1) for line in config.read_text().splitlines())
    values["pcuda_manifest"] = str(manifest)
    config.write_text("".join(f"{key}={value}\n" for key, value in values.items()))
    env["CRYSTAL_PCUDA_MANIFEST"] = str(manifest)
    return env


def schedule(cases, blocks):
    for job in previous.schedule(cases, blocks):
        yield dict(job, variant="integrated")


def checks(run, output):
    output.mkdir()
    build = run / "release"
    cases = [c for c in baseline.manifest_cases(ROOT / "olap_bench/manifest.json")
             if c["status"] in ("current", "current_heavy")]
    parameters = json.loads((previous.PREVIOUS / "contracts-v1/parameters.json").read_text())
    tiny = baseline.load("integrated_tiny", "test/pcuda_stage7_text/validate_gpu.py").workload()
    for name, value in (("cases", cases), ("parameters", parameters), ("tiny-cases", tiny)):
        baseline.write_json(output / (name + ".json"), value)
    for reuse in ("off", "on"):
        for name, workload in (("corpus", cases), ("parameters", parameters)):
            directory = output / (reuse + "-" + name)
            env = environment(directory, build, reuse)
            steps, text = baseline.workload(workload, 2 if name == "corpus" else 1, 1000)
            previous.merged_invoke(directory, [str(build / "db_cli")], env, text, items=steps, reuse=reuse)
        directory = output / (reuse + "-tiny")
        previous.merged_invoke(directory, [str(build / "test_pcuda_text_gpu")],
            environment(directory, build, reuse), "\n".join(item["sql"] for item in tiny) + "\n")
        directory = output / (reuse + "-having")
        previous.merged_invoke(directory, [str(run / "checks-build/integrated_having")],
                               environment(directory, build, reuse))
    for binary in ("integrated_lifetime",):
        directory = output / binary
        previous.merged_invoke(directory, [str(run / "checks-build" / binary)], environment(directory, build))
    for binary in ("test_pcuda_runtime_parameters", "test_pcuda_primitives_sql",
                   "test_pcuda_sql_modules", "test_pcuda_text_resources", "test_manual_ssb_gpu"):
        directory = output / binary
        previous.merged_invoke(directory, [str(build / binary)], environment(directory, build))
    for query in previous.baseline.load("integrated_ssb", "test/ssb_native_data/validate.py").QUERIES:
        directory = output / ("manual-" + query)
        previous.merged_invoke(directory, [str(build / ("ssb_" + query)),
            str(ROOT / "data/ssb/sf10"), "2"], environment(directory, build))
    baseline.write_json(output / "collection-complete.json", dict(
        processes=27, corpus_attempts=len(cases) * 4, expected_corpus_refusals=len(previous.BLOCKED) * 4))


def collect(run, output, blocks, inputs):
    output.mkdir()
    (output / "processes").mkdir()
    cases = [c for c in baseline.manifest_cases(ROOT / "olap_bench/manifest.json")
             if c["query_id"] in previous.MEASURED]
    if len(cases) != 18:
        raise ValueError("Изменились 18 измеряемых форм")
    protected = json.loads(inputs.read_text())
    baseline.ensure_pristine_inputs({"protected_sha256": protected})
    jobs = list(schedule(cases, blocks))
    baseline.write_json(output / "series.json", dict(
        cases=cases, jobs=jobs, trials=9, blocks=blocks, reuse="on",
        expected_processes=len(jobs), expected_results=len(jobs) * 9,
        timing_models=["pcuda-modules-v1"], rowrefs_linked=False,
        caches="Новый appdb на процесс, сохранён внутри повторов; OS/HIP caches не очищались.",
        scope="Настоящий основной db_cli; окно 1000 строк, исходные SQL/native SF10; не полный широкий CPU-ответ.",
        precision="Штатная печать интервалов CLI: 0,001 мс; разбор только после всей серии."))
    for job in jobs:
        if (output / "STOP").exists() or shutil.disk_usage(output).free < 3 * 1024**3:
            raise RuntimeError("Безопасная остановка перед следующим процессом")
        case = next(c for c in cases if c["id"] == job["case_id"])
        directory = output / "processes" / (
            f"b{job['block']:02d}-{job['case_id']}-integrated-window-{'trace' if job['traces'] else 'plain'}")
        env = environment(directory, run / "release", traces=job["traces"])
        items, text = baseline.workload([case], 9, 1000)
        argv = [str(run / "release/pcuda_acceptance_first_result"),
                str(directory / "first-result.json"), str(run / "release/db_cli")]
        before = baseline.native_snapshot()
        previous.merged_invoke(directory, argv, env, text, job=job, items=items)
        baseline.write_json(directory / "state.json", dict(before=before, after=baseline.native_snapshot()))
    baseline.ensure_pristine_inputs({"protected_sha256": protected})
    baseline.write_json(output / "collection-complete.json", dict(processes=len(jobs), results=len(jobs) * 9))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("checks", "series"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blocks", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args()
    if args.action == "checks":
        checks(args.run.resolve(), args.output.resolve())
    else:
        if args.inputs is None:
            raise ValueError("Нужен снимок --inputs")
        collect(args.run.resolve(), args.output.resolve(), args.blocks, args.inputs.resolve())


if __name__ == "__main__":
    main()
