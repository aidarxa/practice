#!/usr/bin/env python3
"""Reproducible, sequential OLAP cold/ready baseline. No Python performance timers.

Collect raw Bash/C++ observations first; parsing, oracles and statistics are a
separate command. The existing runner remains the authority for timing fields.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "test/pcuda_stage0"))
from native_timing import timed_command, read_time, trace_summary

MODEL = "pcuda-modules-v1"
PREFIX = "__OLAP_BASELINE_"
EVENTS = ("plan_codegen", "module_codegen", "compiler", "linker", "loads", "symbols")


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def statements(text):
    """Split this manifest's SQL safely; do not split quoted semicolons/comments."""
    parts, current = [], []
    quote, line_comment, block_comment, i = None, False, False, 0
    while i < len(text):
        ch, pair = text[i], text[i:i+2]
        if line_comment:
            if ch == "\n":
                line_comment = False
                current.append("\n")
        elif block_comment:
            if pair == "*/":
                block_comment = False
                current.append(" ")
                i += 1
        elif quote:
            current.append(ch)
            if ch == quote:
                if i+1 < len(text) and text[i+1] == quote:
                    current.append(ch)
                    i += 1
                else:
                    quote = None
        elif pair in ("--", "/*"):
            line_comment, block_comment = pair == "--", pair == "/*"
            current.append(" ")
            i += 1
        elif ch in ("'", '"', "`"):
            quote = ch
            current.append(ch)
        elif ch == ";":
            if "".join(current).strip():
                parts.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
        i += 1
    if quote or block_comment:
        raise ValueError("Unterminated quoted value/comment in manifest SQL")
    if "".join(current).strip():
        parts.append("".join(current).strip())
    return parts


def manifest_cases(path):
    manifest = json.loads(path.read_text())
    cases = []
    for category in manifest["classes"]:
        for query in category["queries"]:
            sql = (path.parent / query["path"]).read_text()
            for index, statement in enumerate(statements(sql)):
                cases.append(dict(id=f"{query['id']}--s{index}", query_id=query["id"],
                                  class_id=category["id"], status=query["status"],
                                  path=query["path"], statement_index=index, sql=statement,
                                  timeout_sec=int(query.get("timeout_sec", 120))))
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Empty manifest or duplicate statement identity")
    return cases


def condition_order(block):
    """Counterbalance reuse and trace order; compare matching query orders."""
    result = []
    for traces in ((False, True) if block % 2 == 0 else (True, False)):
        for reuse in ((False, True) if (block + traces) % 2 == 0 else (True, False)):
            result.append((reuse, traces))
    return result


def rotated(cases, block):
    # Rotate query files, keeping all statements within a file in their order.
    groups = []
    for case in cases:
        if not groups or groups[-1][0]["query_id"] != case["query_id"]:
            groups.append([])
        groups[-1].append(case)
    position = (block * 11) % len(groups)
    return [case for group in groups[position:] + groups[:position] for case in group]


def process_specs(cases, sessions):
    for block in range(sessions):
        order = rotated(cases, block)
        # Both scenarios occur in each time block, reversing their order.
        for scenario in (("single-session", "isolated") if block % 2 == 0 else ("isolated", "single-session")):
            if scenario == "isolated":
                for case in order:
                    for reuse, traces in condition_order(block):
                        yield block, scenario, reuse, traces, [case]
            else:
                for reuse, traces in condition_order(block):
                    yield block, scenario, reuse, traces, order


def workload(cases, trials, limit):
    items, commands = [], ["\\dump off", "\\timing on", f"\\limit {limit}"]
    for case in cases:
        for trial in range(trials):
            items.append(dict(case_id=case["id"], trial=trial))
            commands += [f"\\echo {PREFIX}{len(items)-1}__", case["sql"] + ";"]
    commands += [f"\\echo {PREFIX}{len(items)}__", "\\q"]
    return items, "\n".join(commands) + "\n"


def ensure_pristine_inputs(run):
    changed = [p for p, expected in run["protected_sha256"].items()
               if not Path(p).is_file() or sha(Path(p)) != expected]
    if changed:
        raise ValueError("Protected inputs changed: " + ", ".join(changed))


def native_snapshot():
    paths = [
        "/proc/loadavg", "/proc/meminfo",
        "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor",
    ]
    for device in sorted(Path("/sys/class/drm").glob("card[0-9]/device")):
        paths += [str(device / name) for name in
                  ("product_name", "gpu_busy_percent", "mem_info_vram_used",
                   "mem_info_gtt_used", "power_dpm_force_performance_level", "pp_dpm_sclk")]
        for sensor in sorted((device / "hwmon").glob("hwmon*")):
            paths += [str(p) for p in sensor.glob("temp*_input")]
    result = {}
    for p in paths:
        try:
            result[p] = Path(p).read_text()
        except (OSError, PermissionError):
            pass
    return result


def stop_child(child):
    """Reap only our dedicated process group, including its compiler children."""
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        return child.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return child.wait()


def interrupted(signum, frame):
    raise KeyboardInterrupt(f"Collection interrupted by signal {signum}")


def prepare(args):
    build, data, manifest = args.build.resolve(), args.data.resolve(), args.manifest.resolve()
    pch_manifest = args.pch_manifest.resolve() if args.pch_manifest else build / "pcuda-jit/toolchain.manifest"
    records = [line.split("\t", 1) for line in pch_manifest.read_text().splitlines() if "\t" in line]
    pch = Path(next(value for key, value in records if key == "pch"))
    required = [build / "db_cli", build / "pcuda_acceptance_first_result",
                build / "bench/loader/ssb_reference", pch_manifest,
                pch, data / "dataset.manifest"]
    if not all(p.is_file() for p in required):
        raise ValueError("Missing selected build, observer, oracle, PCH or native dataset")
    if args.sessions < 1 or args.trials < 2 or args.limit < 1:
        raise ValueError("Require positive sessions/output limit and at least two trials")
    cases = manifest_cases(manifest)
    if args.query:
        cases = [c for c in cases if c["query_id"] in args.query]
        if set(args.query) != {c["query_id"] for c in cases}:
            raise ValueError("Unknown requested query")
    args.out.mkdir(parents=True, exist_ok=False)
    out = args.out.resolve()
    inventory = out / "inventory"
    inventory.mkdir()
    shutil.copyfile(Path(__file__), inventory / "collector.py")
    shutil.copyfile(Path(__file__).with_name("validate_cold_baseline.py"), inventory / "validator.py")
    (out / "processes").mkdir()
    for p in (manifest, ROOT / "crystal.conf", build / "CMakeCache.txt",
              pch_manifest, Path(str(pch_manifest) + ".dryrun.json")):
        if p.is_file():
            shutil.copyfile(p, inventory / p.name)
    sources = out / "sql"
    for case in cases:
        dest = sources / case["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(manifest.parent / case["path"], dest)
    protected = set(required + [manifest])
    protected.update(manifest.parent / c["path"] for c in cases)
    protected.update(p for folder in ("include", "src", "cmake") for p in (ROOT / folder).rglob("*") if p.is_file())
    for line in pch_manifest.read_text().splitlines():
        if line.startswith("file\t"):
            _, expected, file = line.split("\t")
            p = Path(file)
            if sha(p) != expected:
                raise ValueError("PCH/toolchain fingerprint mismatch: " + file)
            protected.add(p)
    # Hash every physical column, including validity files; omit mutable statistics.
    physical = {line.split("\t")[2] for line in (data / "dataset.manifest").read_text().splitlines()
                if line.startswith("column\t")}
    protected.update(data / name for name in physical)
    protected.update(data.glob("*.null*"))
    commands = {
        "revision": ["git", "rev-parse", "HEAD"], "worktree": ["git", "status", "--short"],
        "diff": ["git", "diff", "--", "src", "include", "CMakeLists.txt", "test/queries/sql"],
        "acpp": ["acpp", "--acpp-version"], "clang": ["clang++", "--version"],
        "lld": ["ld.lld", "--version"], "hip": ["hipconfig", "--version"],
        "gpu": ["rocminfo"], "cpu": ["lscpu"], "kernel": ["uname", "-a"],
        "ldd": ["ldd", str(build / "db_cli")], "power": ["powerprofilesctl", "get"],
    }
    for name, argv in commands.items():
        try:
            proc = subprocess.run(argv, cwd=ROOT, capture_output=True, timeout=30)
            (inventory / (name + ".stdout")).write_bytes(proc.stdout)
            (inventory / (name + ".stderr")).write_bytes(proc.stderr)
            if name == "ldd" and proc.returncode == 0:
                protected.update(Path(p.decode()) for p in re.findall(rb"=> (/\S+) \(", proc.stdout)
                                 if Path(p.decode()).is_file())
        except (OSError, subprocess.TimeoutExpired) as error:
            (inventory / (name + ".error")).write_text(str(error))
    # Decode ldd paths before hashing; raw system outputs remain unchanged.
    protected = {Path(os.fsdecode(p)) for p in protected}
    run = dict(version="olap-native-cold-baseline-v1", build=str(build), data=str(data), pch_manifest=str(pch_manifest),
               manifest=str(manifest), cases=cases, sessions=args.sessions, trials=args.trials,
               limit=args.limit, timing_model=args.timing_model,
               expected_processes=args.sessions * 4 * (len(cases) + 1),
               expected_attempts=args.sessions * 8 * len(cases) * args.trials,
               prepared_utc=datetime.now(timezone.utc).isoformat(),
               caches="New process/module/ACPP_APPDB_DIR for every process; retained within it. OS/HIP/driver caches not cleared.",
               collection="Sequential; Bash time wall/user/system, C++ steady_clock query and first-result intervals. No analysis/oracles during collection.",
               fetch="CLI window of up to limit rows; complete execution count, not full-result CPU fetch for larger outputs.",
               protected_sha256={str(p): sha(p) for p in sorted(protected)},
               inherited_environment=dict(os.environ), prepare_snapshot=native_snapshot())
    write_json(out / "series.json", run)
    write_json(out / "inventory/environment.json", dict(os.environ))
    print(f"{out}\n{len(cases)} statements; {run['expected_processes']} processes; {run['expected_attempts']} attempts", flush=True)


def collect(args):
    out = args.series.resolve()
    run = json.loads((out / "series.json").read_text())
    ledger_path = out / "actions.jsonl"
    if ledger_path.exists():
        raise ValueError("Refusing to overwrite/restart an existing collection")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    ensure_pristine_inputs(run)
    (out / "collector.pid").write_text(str(os.getpid()) + "\n")
    build = Path(run["build"])
    conditions = set()
    with ledger_path.open("x", buffering=1) as ledger:
        for number, (block, scenario, reuse, traces, cases) in enumerate(process_specs(run["cases"], run["sessions"])):
            # A user-created STOP file requests a safe stop before the next process.
            if (out / "STOP").exists():
                raise RuntimeError("Collection stopped by STOP file before next process")
            if shutil.disk_usage(out).free < 5 * 1024**3:
                raise RuntimeError("Less than 5 GiB free; preserving artifacts and stopping")
            tag = f"b{block:02d}-{scenario}-{'on' if reuse else 'off'}-{'trace' if traces else 'plain'}"
            if scenario == "isolated":
                tag += "-" + cases[0]["id"]
            directory = out / "processes" / tag
            directory.mkdir()
            for name in ("modules", "tmp", "appdb"):
                (directory / name).mkdir()
            config = directory / "crystal.conf"
            config.write_text(
                f"data_dir={run['data']}\npcuda_manifest={run['pch_manifest']}\n"
                f"device_name=RX 5700 XT\njit_jobs=4\njit_overlap_experiment=off\njit_traces={'on' if traces else 'off'}\n"
                f"jit_keep_artifacts=on\njit_artifact_dir={directory/'modules'}\nextended_timing=on\ndump_generated_code=off\n"
                f"output_limit={run['limit']}\nmemory_guard_enabled=on\nmemory_guard_reserve_fraction=0.10\n"
                f"memory_guard_reserve_bytes=512MiB\nreuse_scratch_buffers={'on' if reuse else 'off'}\n")
            env = dict(run["inherited_environment"], LC_ALL="C", CRYSTAL_CONFIG=str(config),
                       CRYSTAL_DATA_DIR=run["data"], CRYSTAL_DEVICE_NAME="RX 5700 XT",
                       CRYSTAL_PCUDA_MANIFEST=run["pch_manifest"],
                       CRYSTAL_JIT_OVERLAP_EXPERIMENT="off",
                       ACPP_APPDB_DIR=str(directory / "appdb"), TMPDIR=str(directory / "tmp"),
                       ACPP_ADAPTIVITY_LEVEL="1", ACPP_ALLOCATION_TRACKING="1")
            env.pop("PERF_READY_FD", None)
            items, text = workload(cases, run["trials"], run["limit"])
            (directory / "stdin.sql").write_text(text)
            # Watchdog only. Native Bash/C++ record all reported elapsed intervals.
            budget = 120 + sum(c["timeout_sec"] for c in cases) * run["trials"]
            argv = timed_command([build / "pcuda_acceptance_first_result", directory / "first-result.json",
                                  build / "db_cli"], directory / "native.time.json", directory / "stderr.txt")
            # Preserve stderr in the ordered CLI transcript so each rejection is
            # attributable to its SQL marker; Bash time still has a separate file.
            if '2>"$errors"' not in argv[2]:
                raise ValueError("Native timing helper's stderr contract changed")
            argv[2] = argv[2].replace('2>"$errors"', "2>&1")
            record = dict(index=number, block=block, scenario=scenario, reuse=reuse, traces=traces,
                          directory=str(directory.relative_to(out)), items=items, timeout_budget_sec=budget,
                          argv=argv, before=native_snapshot(),
                          environment={k: v for k, v in env.items() if k.startswith(
                              ("CRYSTAL_", "ACPP_", "HIP_", "HSA_", "ROCM_", "GPU_")) or
                              k in ("PATH", "LD_LIBRARY_PATH", "TMPDIR", "LC_ALL")},
                          started_utc=datetime.now(timezone.utc).isoformat())
            write_json(directory / "command.json", record)
            (directory / "command.bash").write_text(
                shlex.join(["env", *(f"{k}={v}" for k, v in record["environment"].items()), *argv])
                + " < " + shlex.quote(str(directory / "stdin.sql")) + "\n")
            timed_out = False
            with (directory / "stdin.sql").open("rb") as stdin, (directory / "stdout.txt").open("wb") as stdout, (
                    directory / "timer.stderr").open("wb") as stderr:
                child = subprocess.Popen(argv, cwd=ROOT, env=env, stdin=stdin, stdout=stdout, stderr=stderr,
                                         start_new_session=True)
                try:
                    rc = child.wait(timeout=budget)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    rc = stop_child(child)
                except BaseException as error:
                    rc = stop_child(child)
                    write_json(directory / "interrupted.json",
                               dict(returncode=rc, error=str(error),
                                    finished_utc=datetime.now(timezone.utc).isoformat()))
                    raise
            record.update(returncode=rc, timed_out=timed_out,
                          finished_utc=datetime.now(timezone.utc).isoformat(), after=native_snapshot())
            write_json(directory / "process.json", record)
            ledger.write(json.dumps({k: v for k, v in record.items() if k not in ("items", "argv", "environment")}) + "\n")
            conditions.add((block, scenario, reuse, traces))
            print(f"{number+1}/{run['expected_processes']} {tag} rc={rc} timeout={timed_out}", flush=True)
            # No metrics, payloads, compiler traces or statistical filters are read here.
            if timed_out:
                raise RuntimeError("Watchdog expired; stopping before more GPU work, raw process artifacts retained")
    ensure_pristine_inputs(run)
    write_json(out / "collection-complete.json",
               dict(processes=number+1, expected_processes=run["expected_processes"],
                    conditions=len(conditions), finished_utc=datetime.now(timezone.utc).isoformat(),
                    preserved_inputs=True))


def segments(text, count):
    result = {}
    for i in range(count):
        begin, end = f"{PREFIX}{i}__\n", f"{PREFIX}{i+1}__\n"
        if text.count(begin) != 1 or text.count(end) != 1:
            result[i] = None
        else:
            result[i] = text.split(begin, 1)[1].split(end, 1)[0]
    return result


def classify(text, metrics):
    if text is None:
        return "missing"
    if "[ERROR]" in text or "Fatal error:" in text:
        if "PCUDA module build failed" in text or "PCUDA PCH" in text:
            return "build-error"
        if "Memory guard" in text or "memory guard" in text or "Insufficient GPU memory" in text:
            return "memory-rejected"
        return "sql-error"
    if "--- Result ---" not in text:
        return "missing-result"
    required = ("total_query_ms", "sql_to_pcuda_ms", "generated_execute_ms", "host_fetch_ms",
                "build_elapsed_ms", "compile_wall_sum_ms", "link_wall_sum_ms")
    if metrics.get("reported_timing_model") != MODEL or any(
            not isinstance(metrics.get(k), (int, float)) or not math.isfinite(metrics[k]) or metrics[k] < 0
            for k in required):
        return "invalid-timing"
    return "executed"


def distribution(values):
    values = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    return dict(n=len(values), median=statistics.median(values), min=min(values), max=max(values)) if values else dict(n=0)


def analyze(args):
    import csv
    out = args.series.resolve()
    if not (out / "collection-complete.json").is_file() and not args.allow_incomplete:
        raise ValueError("Collection incomplete: do not analyze while measurements are running")
    run = json.loads((out / "series.json").read_text())
    target = out / "analysis"
    target.mkdir(exist_ok=False)
    timing = load("baseline_timing", "olap_bench/tools/run_olap_bench.py")
    typed = load("baseline_rows", "test/pcuda_stage1/validate_cli.py")
    cases = {c["id"]: c for c in run["cases"]}
    processes, records, trace_records = [], [], []
    for path in sorted((out / "processes").glob("*/process.json")):
        process = json.loads(path.read_text())
        directory = path.parent
        text = (directory / "stdout.txt").read_text(errors="replace")
        pieces = segments(text, len(process["items"]))
        for i, item in enumerate(process["items"]):
            case = cases[item["case_id"]]
            segment = pieces[i]
            metrics = timing.parse_metrics(segment) if segment is not None else {}
            record = dict(process=process["index"], directory=process["directory"], block=process["block"],
                          scenario=process["scenario"], reuse=process["reuse"], traces=process["traces"],
                          **{k: v for k, v in case.items() if k != "sql"}, **item, **metrics)
            record["outcome"] = classify(segment, metrics)
            if record["outcome"] == "executed":
                try:
                    columns, rows, count = typed.parse_rows(segment)
                    record.update(columns=columns, rows=rows, visible_rows=len(rows), row_count=count)
                except ValueError as error:
                    record.update(outcome="invalid-result", detail=str(error))
            else:
                record["detail"] = "\n".join(l for l in (segment or "").splitlines()
                                           if "[ERROR]" in l or "Fatal error:" in l)[:4000]
            record["zero_module_work"] = all(metrics.get("module_" + key + "_calls") == 0 for key in EVENTS)
            records.append(record)
        try:
            process["native_process_ms"] = read_time(directory / "native.time.json")
        except (ValueError, OSError):
            pass
        first = directory / "first-result.json"
        process["first_result"] = json.loads(first.read_text()) if first.exists() else None
        process["transcript_diagnostics"] = "\n".join(
            line for line in text.splitlines() if "[ERROR]" in line or "Fatal error:" in line)[-12000:]
        processes.append(process)
        for p in (directory / "modules").glob("db-pcuda-*/*/*.json"):
            if p.name.endswith((".clang.json", ".lld.json")):
                trace_records.append(dict(process=process["index"], path=str(p.relative_to(out)),
                                          summary_ms=trace_summary(p)))
    raw = target / "records.jsonl"
    with raw.open("x") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    write_json(target / "processes.json", processes)
    write_json(target / "compiler-traces.json", trace_records)
    metrics = ["total_query_ms", "sql_to_pcuda_ms", "prepare_ms", "codegen_ms", "build_elapsed_ms",
               "compile_wall_sum_ms", "compile_user_sum_ms", "compile_system_sum_ms",
               "link_wall_sum_ms", "link_user_sum_ms", "link_system_sum_ms",
               "library_load_ms", "generated_execute_ms", "host_fetch_ms"]
    groups = defaultdict(list)
    for r in records:
        groups[(r["id"], r["scenario"], r["reuse"], r["traces"], r["trial"] == 0)].append(r)
    aggregates = []
    for (name, scenario, reuse, traces, first), rows in sorted(groups.items()):
        good = [r for r in rows if r["outcome"] == "executed"]
        by_block = defaultdict(list)
        for r in good:
            by_block[r["block"]].append(r)
        row = dict(id=name, query_id=cases[name]["query_id"], class_id=cases[name]["class_id"],
                   declared_status=cases[name]["status"], scenario=scenario, reuse=reuse, traces=traces,
                   phase="first" if first else "repeat", attempts=len(rows), executed=len(good),
                   outcomes=dict(Counter(r["outcome"] for r in rows)),
                   blocks=len(by_block), ready_without_module_work=sum(r["zero_module_work"] for r in good),
                   samples={k: distribution([r.get(k) for r in good]) for k in metrics},
                   process_medians={k: distribution([statistics.median(
                       r[k] for r in block if isinstance(r.get(k), (int, float)))
                       for block in by_block.values() if any(isinstance(r.get(k), (int, float)) for r in block)])
                                    for k in metrics})
        aggregates.append(row)
    write_json(target / "aggregates.json", aggregates)
    fields = ["id", "query_id", "class_id", "declared_status", "scenario", "reuse", "traces", "phase",
              "attempts", "executed", "blocks", "ready_without_module_work", "outcomes"]
    fields += [k + suffix for k in metrics for suffix in ("_median", "_min", "_max")]
    with (target / "summary.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in aggregates:
            result = {k: row[k] for k in fields[:13]}
            result["outcomes"] = json.dumps(row["outcomes"], sort_keys=True)
            for k in metrics:
                for suffix in ("median", "min", "max"):
                    result[k + "_" + suffix] = row["samples"][k].get(suffix)
            writer.writerow(result)
    report = dict(complete=(out / "collection-complete.json").exists(), processes=len(processes),
                  expected_processes=run["expected_processes"], attempts=len(records),
                  expected_attempts=run["expected_attempts"], outcomes=dict(Counter(r["outcome"] for r in records)),
                  clang_traces=sum(p["path"].endswith(".clang.json") for p in trace_records),
                  lld_traces=sum(p["path"].endswith(".lld.json") for p in trace_records),
                  correctness="Execution/typed parsing only here; independent oracles require separate offline validation.",
                  caches=run["caches"], fetch=run["fetch"], timing_model=MODEL)
    write_json(target / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--build", type=Path, default=ROOT / "build/pcuda-release")
    prep.add_argument("--data", type=Path, default=ROOT / "data/ssb/sf10")
    prep.add_argument("--manifest", type=Path, default=ROOT / "olap_bench/manifest.json")
    prep.add_argument("--pch-manifest", type=Path, help="Separate compatible PCH/manifest without overwriting the selected build")
    prep.add_argument("--timing-model", choices=(MODEL,), default=MODEL)
    prep.add_argument("--sessions", type=int, default=7)
    prep.add_argument("--trials", type=int, default=9)
    prep.add_argument("--limit", type=int, default=1000)
    prep.add_argument("--query", action="append")
    measure = sub.add_parser("collect")
    measure.add_argument("--series", type=Path, required=True)
    analysis = sub.add_parser("analyze")
    analysis.add_argument("--series", type=Path, required=True)
    analysis.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    return {"prepare": prepare, "collect": collect, "analyze": analyze}[args.mode](args)


if __name__ == "__main__":
    main()
