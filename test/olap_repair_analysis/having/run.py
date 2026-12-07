#!/usr/bin/env python3
"""Отдельный сбор и последующий разбор HAVING. Python не измеряет время."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "olap_bench/tools"))
import cold_baseline as baseline

VARIANTS = ("original", "record", "infer")
QUERIES = ("having_01_sum_threshold", "alias_02_table_column_aliases")


def schedule(cases, sessions):
    """Каждая форма начинает собственный процесс; порядок вариантов вращается."""
    for block in range(sessions):
        order = cases[block % len(cases):] + cases[:block % len(cases)]
        variants = VARIANTS[block % 3:] + VARIANTS[:block % 3]
        for case in order:
            for variant in variants:
                for traces in ((False, True) if block % 2 == 0 else (True, False)):
                    yield block, case["id"], variant, traces


def configuration(template, directory, traces, reuse):
    values = dict(line.split("=", 1) for line in template.splitlines()
                  if line.strip() and not line.lstrip().startswith("#"))
    values.update(jit_traces="on" if traces else "off", jit_overlap_experiment="off",
                  jit_keep_artifacts="on", jit_artifact_dir=str(directory / "modules"),
                  extended_timing="on", dump_generated_code="off",
                  reuse_scratch_buffers=reuse)
    if values.get("memory_guard_enabled") != "on":
        raise ValueError("Опыт не разрешает отключать защиту памяти")
    return "".join(f"{key}={value}\n" for key, value in values.items())


def correct_rows(rows, count, expected):
    wanted = [tuple(row) for row in expected["rows"]]
    return count == len(wanted) and (
        rows == wanted if expected["ordered"] else Counter(rows) == Counter(wanted))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_process(args, directory, cases, variant, traces):
    """Никакие результаты или traces до завершения всей серии не разбираются."""
    directory.mkdir()
    for name in ("appdb", "modules", "tmp"):
        (directory / name).mkdir()
    config = directory / "crystal.conf"
    config.write_text(configuration(args.config.read_text(), directory, traces, args.reuse))
    values = dict(line.split("=", 1) for line in config.read_text().splitlines())
    env = dict(os.environ, LC_ALL="C", CRYSTAL_CONFIG=str(config),
               CRYSTAL_DATA_DIR=values["data_dir"], CRYSTAL_DEVICE_NAME=values["device_name"],
               CRYSTAL_PCUDA_MANIFEST=values["pcuda_manifest"],
               CRYSTAL_JIT_OVERLAP_EXPERIMENT="off", CRYSTAL_REPAIR_VARIANT=variant,
               ACPP_APPDB_DIR=str(directory / "appdb"), TMPDIR=str(directory / "tmp"),
               ACPP_ADAPTIVITY_LEVEL="1", ACPP_ALLOCATION_TRACKING="1")
    env.pop("PERF_READY_FD", None)
    items, text = baseline.workload(cases, args.trials, int(values["output_limit"]))
    (directory / "stdin.sql").write_text(text)
    command = baseline.timed_command(
        [args.observer, directory / "first-result.json", args.binary],
        directory / "native.time.json", directory / "stderr.txt")
    if '2>"$errors"' not in command[2]:
        raise ValueError("Изменился контракт нативного таймера")
    command[2] = command[2].replace('2>"$errors"', "2>&1")
    record = dict(command=command, items=items, variant=variant, traces=traces,
                  reuse=args.reuse, before=baseline.native_snapshot(),
                  environment={key: value for key, value in env.items()
                               if key.startswith(("CRYSTAL_", "ACPP_", "HIP_", "HSA_", "ROCM_", "GPU_"))
                               or key in ("LC_ALL", "TMPDIR", "PATH", "LD_LIBRARY_PATH")},
                  started_utc=datetime.now(timezone.utc).isoformat())
    baseline.write_json(directory / "command.json", record)
    with (directory / "stdin.sql").open("rb") as stdin, (directory / "stdout.txt").open("wb") as stdout, (
            directory / "timer.stderr").open("wb") as stderr:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=stdin, stdout=stdout, stderr=stderr,
                                 start_new_session=True)
        try:
            code = child.wait(timeout=300)
        except BaseException:
            baseline.stop_child(child)
            raise
    record.update(returncode=code, after=baseline.native_snapshot(),
                  finished_utc=datetime.now(timezone.utc).isoformat())
    baseline.write_json(directory / "process.json", record)
    if code:
        raise RuntimeError(f"Процесс завершился с кодом {code}: {directory}")
    return record


def collect(args):
    if args.sessions < 1 or args.trials < 2:
        raise ValueError("Нужны хотя бы один процесс и два исполнения")
    cases = [case for case in baseline.manifest_cases(ROOT / "olap_bench/manifest.json")
             if case["query_id"] in QUERIES]
    if len(cases) != 2:
        raise ValueError("Изменился набор двух исходных HAVING")
    args.out.mkdir(parents=True)
    (args.out / "processes").mkdir()
    protected = json.loads(args.protected_inputs.read_text())
    for path in [args.binary, args.observer, args.config, Path(__file__)]:
        protected[str(path.resolve())] = digest(path)
    baseline.ensure_pristine_inputs({"protected_sha256": protected})
    baseline.write_json(args.out / "series.json",
                        dict(cases=cases, sessions=args.sessions, trials=args.trials, reuse=args.reuse,
                             expected_processes=args.sessions * 12,
                             expected_attempts=args.sessions * 12 * args.trials,
                             protected_sha256=protected,
                             caches="Новый appdb на процесс; повторы сохраняют его. OS/HIP caches не очищаются.",
                             timing_model=args.timing_model,
                             binary=str(args.binary), observer=str(args.observer)))
    by_id = {case["id"]: case for case in cases}
    with (args.out / "actions.jsonl").open("x", buffering=1) as log:
        for block, case_id, variant, traces in schedule(cases, args.sessions):
            if (args.out / "STOP").exists() or shutil.disk_usage(args.out).free < 5 * 1024**3:
                raise RuntimeError("Безопасная остановка перед следующим процессом")
            directory = args.out / "processes" / f"b{block:02d}-{case_id}-{variant}-{'trace' if traces else 'plain'}"
            record = run_process(args, directory, [by_id[case_id]], variant, traces)
            log.write(json.dumps(dict(action="завершён отдельный процесс", reason="ротация по заранее заданной схеме",
                                      block=block, directory=str(directory), exit=record["returncode"])) + "\n")
            print(directory.name, "exit=0", flush=True)
    baseline.ensure_pristine_inputs({"protected_sha256": protected})
    baseline.write_json(args.out / "collection-complete.json",
                        dict(processes=args.sessions * 12, finished_utc=datetime.now(timezone.utc).isoformat()))


def analyze(args):
    if not (args.out / "collection-complete.json").is_file():
        raise ValueError("Серия не завершена: разбор во время измерений запрещён")
    target = args.out / "analysis"
    target.mkdir()
    oracle = json.loads(args.oracle.read_text())["complete"]
    row_parser = baseline.load("having_rows", "test/pcuda_stage1/validate_cli.py")
    timing = baseline.load("having_timing", "olap_bench/tools/run_olap_bench.py")
    series = json.loads((args.out / "series.json").read_text())
    cases = {case["id"]: case for case in series["cases"]}
    records, processes, traces = [], [], []
    for path in sorted((args.out / "processes").glob("*/process.json")):
        process = json.loads(path.read_text())
        text = (path.parent / "stdout.txt").read_text()
        pieces = baseline.segments(text, len(process["items"]))
        for i, item in enumerate(process["items"]):
            piece = pieces[i]
            metrics = timing.parse_metrics(piece or "")
            outcome = baseline.classify(piece, metrics)
            columns, rows, count = row_parser.parse_rows(piece) if outcome == "executed" else ([], [], None)
            query = cases[item["case_id"]]["query_id"]
            records.append(dict(directory=path.parent.name, variant=process["variant"],
                                traces=process["traces"], query=query, **item, metrics=metrics,
                                outcome=outcome, columns=columns, rows=rows, count=count,
                                correct=outcome == "executed" and correct_rows(rows, count, oracle[query]),
                                zero_module_work=all(metrics.get("module_" + key + "_calls") == 0
                                                     for key in baseline.EVENTS)))
        processes.append(dict(directory=path.parent.name, variant=process["variant"], traces=process["traces"],
                              native_time=baseline.read_time(path.parent / "native.time.json"),
                              first_result=json.loads((path.parent / "first-result.json").read_text())))
        for trace in (path.parent / "modules").rglob("*.json"):
            if trace.name.endswith((".clang.json", ".lld.json")):
                traces.append(dict(path=str(trace.relative_to(args.out)),
                                   summary_ms=baseline.trace_summary(trace)))
    groups = defaultdict(list)
    for record in records:
        groups[(record["query"], record["variant"], record["traces"], record["trial"] == 0)].append(record)
    aggregates = []
    for (query, variant, traced, first), rows in sorted(groups.items()):
        by_process = defaultdict(list)
        for row in rows:
            by_process[row["directory"]].append(row)
        names = [name for name, value in rows[0]["metrics"].items()
                 if name.endswith("_ms") and isinstance(value, (int, float))]
        distributions = {name: baseline.distribution([
            statistics.median(row["metrics"][name] for row in batch) for batch in by_process.values()])
                         for name in names}
        aggregates.append(dict(query=query, variant=variant, traces=traced,
                               phase="first" if first else "repeat", attempts=len(rows),
                               correct=sum(row["correct"] for row in rows),
                               zero_module_work=sum(row["zero_module_work"] for row in rows),
                               process_medians=distributions))
    report = dict(processes=len(processes), attempts=len(records),
                  expected_processes=series["expected_processes"], expected_attempts=series["expected_attempts"],
                  fixed_attempts=sum(row["variant"] != "original" for row in records),
                  fixed_correct=sum(row["variant"] != "original" and row["correct"] for row in records),
                  original_zero_rows=sum(row["variant"] == "original" and row["count"] == 0 for row in records),
                  warm_without_module_work=sum(row["trial"] > 0 and row["zero_module_work"] for row in records),
                  clang_traces=sum(trace["path"].endswith(".clang.json") for trace in traces),
                  lld_traces=sum(trace["path"].endswith(".lld.json") for trace in traces))
    for name, data in [("records", records), ("processes", processes), ("traces", traces),
                       ("aggregates", aggregates), ("report", report)]:
        baseline.write_json(target / f"{name}.json", data)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["fixed_correct"] != report["fixed_attempts"] or len(records) != series["expected_attempts"]:
        raise RuntimeError("Есть неправильные ответы или отсутствующие попытки")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("collect")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--binary", type=Path, required=True)
    run.add_argument("--observer", type=Path, required=True)
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--protected-inputs", type=Path, required=True)
    run.add_argument("--timing-model", choices=(baseline.MODEL,), required=True)
    run.add_argument("--sessions", type=int, default=7)
    run.add_argument("--trials", type=int, default=9)
    run.add_argument("--reuse", choices=("on", "off"), default="on")
    check = sub.add_parser("analyze")
    check.add_argument("--out", type=Path, required=True)
    check.add_argument("--oracle", type=Path, required=True)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    collect(args) if args.action == "collect" else analyze(args)


if __name__ == "__main__":
    main()
