#!/usr/bin/env python3
"""Сбор отдельно от разбора: настоящий CLI, native timing, без Python-таймера."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "olap_bench/tools"))
import cold_baseline as baseline

previous = baseline.load("jit_previous_runner", "test/olap_repair_analysis/integration/run.py")
invoke = previous.previous.merged_invoke
BLOCKED = previous.previous.BLOCKED
ABLATION = ("q11", "q21", "q42")
VARIANTS = {
    "batch": dict(build="control-release", overlap=False, reuse=False),
    "queue": dict(build="release", overlap=False, reuse=False),
    "overlap": dict(build="release", overlap=True, reuse=False),
    "reuse": dict(build="release", overlap=True, reuse=True),
}


def environment(directory, build, overlap, reuse, traces=False, slots=4, manifest=None):
    directory.mkdir()
    for name in ("appdb", "modules", "tmp"):
        (directory / name).mkdir()
    values = dict(data_dir=str(ROOT / "data/ssb/sf10"), device_name="RX 5700 XT",
                  pcuda_manifest=str(manifest or build / "pcuda-jit/toolchain.manifest"),
                  jit_jobs=str(slots), jit_artifact_dir=str(directory / "modules"),
                  jit_keep_artifacts="on", jit_traces="on" if traces else "off",
                  jit_overlap_experiment="on" if overlap else "off",
                  reuse_scratch_buffers="on" if reuse else "off",
                  memory_guard_enabled="on", memory_guard_reserve_fraction="0.10",
                  memory_guard_reserve_bytes="512MiB", output_limit="1000",
                  extended_timing="on", dump_generated_code="off")
    config = directory / "crystal.conf"
    config.write_text("".join(f"{key}={value}\n" for key, value in values.items()))
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("CRYSTAL_REPAIR_") and key not in ("PERF_READY_FD", "CRYSTAL_QUERY_CHECKPOINT_LOG")}
    env.update(LC_ALL="C", CRYSTAL_CONFIG=str(config), CRYSTAL_DATA_DIR=values["data_dir"],
               CRYSTAL_DEVICE_NAME=values["device_name"], CRYSTAL_PCUDA_MANIFEST=values["pcuda_manifest"],
               CRYSTAL_JIT_OVERLAP_EXPERIMENT=str(int(overlap)), ACPP_ADAPTIVITY_LEVEL="1",
               ACPP_ALLOCATION_TRACKING="1", ACPP_APPDB_DIR=str(directory / "appdb"),
               TMPDIR=str(directory / "tmp"))
    return env


def cases():
    result = [case for case in baseline.manifest_cases(ROOT / "olap_bench/manifest.json")
              if case["status"] in ("current", "current_heavy")]
    if len(result) != 66:
        raise ValueError("Изменился согласованный корпус 66 выражений")
    return result


def reuse_completed(directory, resume, binary, text):
    if resume is None:
        return False
    source = resume / directory.name
    status = source / "exit.json"
    if not status.is_file() or json.loads(status.read_text())["returncode"] != 0:
        return False
    command = json.loads((source / "command.json").read_text())
    if command["binary_sha256"] != baseline.sha(binary) or (source / "stdin.sql").read_text() != text:
        raise ValueError("Исходники/вход завершённой проверки не совпадают")
    directory.symlink_to(source, target_is_directory=True)
    return True


def collect_checks(run, output, resume=None):
    output.mkdir()
    corpus = cases()
    parameters = json.loads((ROOT / "build/olap-repair-analysis/combined-20261206-v1/contracts-v1/parameters.json").read_text())
    baseline.write_json(output / "cases.json", corpus)
    baseline.write_json(output / "parameters.json", parameters)
    for overlap in (False, True):
        for reuse in (False, True):
            for name, workload, trials in (("corpus", corpus, 2), ("parameters", parameters, 1)):
                directory = output / f"o{int(overlap)}-r{int(reuse)}-{name}"
                items, text = baseline.workload(workload, trials, 1000)
                if reuse_completed(directory, resume, run / "release/db_cli", text):
                    continue
                env = environment(directory, run / "release", overlap, reuse)
                invoke(directory, [str(run / "release/db_cli")], env, text,
                       items=items, overlap=overlap, reuse=reuse, collection=name)
    tiny = baseline.load("jit_tiny", "test/pcuda_stage7_text/validate_gpu.py").workload()
    baseline.write_json(output / "tiny-cases.json", tiny)
    directory = output / "tiny-overlap-reuse"
    invoke(directory, [str(run / "release/test_pcuda_text_gpu")],
           environment(directory, run / "release", True, True),
           "\n".join(item["sql"] for item in tiny) + "\n")
    for query in previous.previous.baseline.load("jit_native_ssb", "test/ssb_native_data/validate.py").QUERIES:
        directory = output / ("manual-" + query)
        invoke(directory, [str(run / "release" / ("ssb_" + query)),
                           str(ROOT / "data/ssb/sf10"), "2"],
               environment(directory, run / "release", True, True))
    for name in ("integrated_having", "integrated_lifetime"):
        directory = output / name
        invoke(directory, [str(run / "checks-build/integration" / name)],
               environment(directory, run / "release", True, True))
    baseline.write_json(output / "collection-complete.json", dict(
        corpus_attempts=66 * 2 * 4, parameter_attempts=len(parameters) * 4,
        scope="Окно CLI, не полный payload всех широких ответов"))


def collect_long(run, output, observed=True, build=None):
    output.mkdir()
    corpus = cases()
    sequence = corpus + list(reversed(corpus))
    baseline.write_json(output / "cases.json", corpus)
    items, text = baseline.workload(sequence, 1, 1000)
    # Occurrence is not a new SQL shape; keep its direction explicit.
    for index, item in enumerate(items):
        item.update(direction="forward" if index < len(corpus) else "reverse",
                    position=index, ready_return=index >= len(corpus))
    directory = output / ("overlap-reuse-forward-reverse" if observed else "plain-forward-reverse")
    build = build or run / "release"
    env = environment(directory, build, True, True)
    if observed:
        env["CRYSTAL_REPAIR_ALLOCATION_LOG"] = str(directory / "allocations.jsonl")
        env["CRYSTAL_QUERY_CHECKPOINT_LOG"] = str(directory / "checkpoints.jsonl")
    binary = run / "checks-build/integration/integrated_observed_cli" if observed else build / "db_cli"
    invoke(directory, [str(binary)],
           env, text, items=items, overlap=True, reuse=True, collection="long-session")
    baseline.write_json(output / "collection-complete.json", dict(
        processes=1, attempts=len(items), observed=observed, sequence="66 forward then 66 reverse; one db_cli"))


def schedule(selected, blocks):
    if not 1 <= blocks <= 3:
        raise ValueError("Разрешено 1..3 процесса на условие и traces-режим")
    for block in range(blocks):
        order = selected[(block * 3) % len(selected):] + selected[:(block * 3) % len(selected)]
        for position, case in enumerate(order):
            variants = list(VARIANTS) if case["query_id"] in ABLATION else ["batch", "reuse"]
            shift = (block + position) % len(variants)
            variants = variants[shift:] + variants[:shift]
            for traces in ((False, True) if block % 2 == 0 else (True, False)):
                for variant in variants:
                    yield dict(block=block, case_id=case["id"], query=case["query_id"],
                               variant=variant, traces=traces)


def collect_series(run, output, blocks):
    output.mkdir()
    (output / "processes").mkdir()
    selected = [case for case in cases() if case["query_id"] in previous.previous.MEASURED]
    if len(selected) != 18:
        raise ValueError("Изменились 18 измеряемых форм")
    protected = set(ROOT.glob("include/**/*.h")) | set(ROOT.glob("src/**/*.cpp"))
    protected.update(ROOT / "olap_bench" / case["path"] for case in selected)
    for build in ("release", "control-release"):
        protected.update((run / build / "db_cli", run / build / "pcuda-jit/toolchain.manifest",
                          run / build / "pcuda-jit/jit_headers.pch"))
    protected.update((ROOT / "data/ssb/sf10/dataset.manifest", ROOT / "olap_bench/manifest.json"))
    hashes = {str(path): baseline.sha(path) for path in sorted(protected)}
    baseline.write_json(output / "inputs.json", hashes)
    jobs = list(schedule(selected, blocks))
    baseline.write_json(output / "series.json", dict(
        cases=selected, variants=VARIANTS, jobs=jobs, blocks=blocks, trials=9,
        processes=len(jobs), results=len(jobs)*9, ablation_queries=ABLATION,
        model="pcuda-modules-v1; overlap variants pcuda-modules-overlap-exp-v1",
        caches="New appdb/process; retained within eight repeats; OS/HIP caches not cleared",
        scope="18 working forms batch-vs-combined; queue/overlap/reuse separated on Q1.1/Q2.1/Q4.2",
        control="Same workspace cleanup, former batch compiler; common native PCH/manifest for every condition; no R1; CPU result window=1000"))
    baseline.ensure_pristine_inputs({"protected_sha256": hashes})
    for job in jobs:
        if (output / "STOP").exists() or shutil.disk_usage(output).free < 3 * 1024**3:
            raise RuntimeError("Безопасная остановка перед следующим процессом")
        variant = VARIANTS[job["variant"]]
        build = run / variant["build"]
        case = next(case for case in selected if case["id"] == job["case_id"])
        directory = output / "processes" / (
            f"b{job['block']:02d}-{job['case_id']}-{job['variant']}-{'trace' if job['traces'] else 'plain'}")
        env = environment(directory, build, variant["overlap"], variant["reuse"], job["traces"],
                          manifest=run / "release/pcuda-jit/toolchain.manifest")
        items, text = baseline.workload([case], 9, 1000)
        argv = [str(run / "release/pcuda_acceptance_first_result"),
                str(directory / "first-result.json"), str(build / "db_cli")]
        before = baseline.native_snapshot()
        invoke(directory, argv, env, text, items=items, job=job,
               cli_sha256=hashes[str(build / "db_cli")])
        baseline.write_json(directory / "state.json", dict(before=before, after=baseline.native_snapshot()))
    baseline.ensure_pristine_inputs({"protected_sha256": hashes})
    baseline.write_json(output / "collection-complete.json", dict(processes=len(jobs), results=len(jobs)*9))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("checks", "long", "long-plain", "series"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path, help="Только завершённые correctness-процессы с тем же binary/stdin.")
    parser.add_argument("--build", type=Path, help="Готовая сборка только для long-plain; измеренная release не перезаписывается.")
    parser.add_argument("--blocks", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--timing-model", choices=("pcuda-modules-v1",), required=True,
                        help="Базовая модель; overlap conditions явно маркируются экспериментальной.")
    args = parser.parse_args()
    if args.build and args.action != "long-plain":
        parser.error("--build разрешён только для long-plain")
    if args.action == "checks":
        collect_checks(args.run.resolve(), args.output.resolve(), args.resume.resolve() if args.resume else None)
    elif args.action in ("long", "long-plain"):
        collect_long(args.run.resolve(), args.output.resolve(), args.action == "long",
                     args.build.resolve() if args.build else None)
    else:
        collect_series(args.run.resolve(), args.output.resolve(), args.blocks)


if __name__ == "__main__":
    main()
