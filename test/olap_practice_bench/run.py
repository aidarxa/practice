#!/usr/bin/env python3
"""Collect the agreed 1 cold +3 hot and one SSB-first session; never time SQL in Python."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "olap_bench/tools"))
import cold_baseline as baseline

MODEL = "pcuda-modules-overlap-exp-v1"
PREFIX = "__OLAP_PRACTICE_"


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ordered_cases(manifest):
    selected = [c for c in baseline.manifest_cases(manifest)
                if c["status"] in ("current", "current_heavy")]
    return ([c for c in selected if c["class_id"] == "07_ssb_standard"] +
            [c for c in selected if c["class_id"] != "07_ssb_standard"])


def processes(cases):
    for case in cases:
        yield "isolated-" + case["id"], [
            dict(case=case, phase="cold" if trial == 0 else f"hot{trial}", trial=trial)
            for trial in range(4)]
    yield "long-session", [dict(case=case, phase="session-first", trial=0) for case in cases]


def workload(items):
    lines = ["\\dump off", "\\timing on", "\\limit all"]
    for index, item in enumerate(items):
        lines += [f"\\echo {PREFIX}{index}__", item["case"]["sql"] + ";"]
    lines += [f"\\echo {PREFIX}{len(items)}__", "\\q"]
    return "\n".join(lines) + "\n"


def compiler_environment(records):
    env = dict(os.environ, LC_ALL="C")
    for record in records:
        if record[0] == "compiler_env_unset":
            env.pop(record[1], None)
        elif record[0] == "compiler_env_set":
            env[record[1]] = record[2]
    return env


def probe_manifest(manifest, directory):
    directory.mkdir()
    records = [line.split("\t") for line in manifest.read_text().splitlines()[1:]]
    mismatches = [r[2] for r in records if r[0] == "file" and
                  (not Path(r[2]).is_file() or digest(r[2]) != r[1])]
    write(directory / "fingerprints.json", dict(manifest=str(manifest), mismatches=mismatches))
    if mismatches:
        return False
    fields = {r[0]: r[1] for r in records if len(r) == 2}
    flags = [r[1] for r in records if r[0] == "compile_arg"]
    source = directory / "probe.cpp"
    source.write_text("int olap_practice_pch_probe;\n")
    argv = [fields["compiler"], *flags, "-include-pch", fields["pch"],
            "-c", str(source), "-o", str(directory / "probe.o")]
    native = baseline.timed_command(argv, directory / "native.time.json", directory / "stderr.txt")
    write(directory / "command.json", dict(argv=native, compiler_argv=argv))
    with (directory / "stdout.txt").open("wb") as stdout, (directory / "timer.stderr").open("wb") as stderr:
        child = subprocess.run(native, env=compiler_environment(records), cwd=ROOT,
                               stdout=stdout, stderr=stderr, timeout=120)
    write(directory / "status.json", dict(returncode=child.returncode,
                                          native_time=baseline.read_time(directory / "native.time.json")))
    return child.returncode == 0


def prepare(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    inventory = out / "inventory"
    inventory.mkdir()
    build, data = args.build.resolve(), args.data.resolve()
    manifest = ROOT / "olap_bench/manifest.json"
    cases = ordered_cases(manifest)
    if len(cases) != 66 or sum(c["class_id"] == "07_ssb_standard" for c in cases) != 13:
        raise ValueError("This agreed workload requires 66 statements including 13 SSB")
    for path in (build / "db_cli", build / "bench/loader/ssb_reference",
                 data / "dataset.manifest"):
        if not path.is_file():
            raise ValueError("Missing selected build or dataset: " + str(path))
    candidates = [build / "pcuda-jit/toolchain.manifest"]
    if args.fallback_manifest:
        candidates.append(args.fallback_manifest.resolve())
    selected = None
    for index, candidate in enumerate(candidates):
        if probe_manifest(candidate, inventory / f"pch-probe-{index}"):
            selected = candidate
            break
    if selected is None:
        raise RuntimeError("No compatible PCH; no db_cli queries have been executed")
    commands = {
        "revision": ["git", "rev-parse", "HEAD"], "worktree": ["git", "status", "--short"],
        "kernel": ["uname", "-a"], "cpu": ["lscpu"], "gpu": ["rocminfo"],
        "acpp": ["acpp", "--acpp-version"], "clang": ["clang++", "--version"],
        "lld": ["ld.lld", "--version"], "hip": ["hipconfig", "--version"],
        "ldd": ["ldd", str(build / "db_cli")], "zstd": ["zstd", "--version"],
    }
    protected = {build / "db_cli", build / "bench/loader/ssb_reference",
                 data / "dataset.manifest", manifest, ROOT / "crystal.conf", selected}
    for name, argv in commands.items():
        try:
            result = subprocess.run(argv, capture_output=True, timeout=60, cwd=ROOT)
            (inventory / f"{name}.stdout").write_bytes(result.stdout)
            (inventory / f"{name}.stderr").write_bytes(result.stderr)
            write(inventory / f"{name}.command.json", dict(argv=argv, returncode=result.returncode))
            if name == "ldd":
                import re
                protected.update(Path(os.fsdecode(p)) for p in
                                 re.findall(rb"=> (/\S+) \(", result.stdout)
                                 if Path(os.fsdecode(p)).is_file())
        except (OSError, subprocess.TimeoutExpired) as error:
            (inventory / f"{name}.error").write_text(str(error))
    for source in (Path(__file__), Path(__file__).with_name("analyze.py"),
                   ROOT / "olap_bench/METHODOLOGY.md", ROOT / "crystal.conf",
                   build / "CMakeCache.txt", selected):
        shutil.copyfile(source, inventory / source.name)
    records = [line.split("\t") for line in selected.read_text().splitlines()[1:]]
    protected.update(Path(r[2]) for r in records if r[0] == "file")
    for line in (data / "dataset.manifest").read_text().splitlines():
        if line.startswith("column\t"):
            protected.add(data / line.split("\t")[2])
    protected.update(data.glob("*.null*"))
    for directory in ("src", "include", "cmake"):
        protected.update(p for p in (ROOT / directory).rglob("*") if p.is_file())
    for case in cases:
        source = manifest.parent / case["path"]
        protected.add(source)
        target = out / "sql" / case["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)
    metadata = dict(
        version="olap-practice-1cold-3hot-v1", prepared_utc=stamp(), build=str(build),
        data=str(data), pch_manifest=str(selected), cases=cases, timing_model=MODEL,
        processes=67, expected_attempts=330, trials=4, output_limit="all",
        traces=False, jobs=12, overlap=True, reuse=True, device="RX 5700 XT",
        stdout_storage="Lossless zstd -1 -T1; no output filtering during collection.",
        timing="Native db_cli Total query time; Bash time only for the complete process.",
        caches="New process and empty appdb per process; retained within it; OS/driver caches not cleared.",
        protected_sha256={str(p): digest(p) for p in sorted(protected)},
        inherited_environment=dict(os.environ), snapshot=baseline.native_snapshot())
    write(out / "series.json", metadata)
    print(f"{out}\n67 processes; 264 isolated +66 long-session attempts; full CPU answers", flush=True)


def config_text(run, directory):
    return (
        f"data_dir={run['data']}\npcuda_manifest={run['pch_manifest']}\n"
        f"device_name={run['device']}\njit_jobs={run['jobs']}\n"
        "jit_overlap_experiment=on\nreuse_scratch_buffers=on\njit_traces=off\n"
        f"jit_keep_artifacts=on\njit_artifact_dir={directory / 'modules'}\n"
        "extended_timing=on\ndump_generated_code=off\noutput_limit=all\n"
        "memory_guard_enabled=on\nmemory_guard_reserve_fraction=0.10\n"
        "memory_guard_reserve_bytes=512MiB\n")


def collect(args):
    out = args.series.resolve()
    run = json.loads((out / "series.json").read_text())
    if (out / "actions.jsonl").exists():
        raise ValueError("Refusing to restart or overwrite this collection")
    baseline.ensure_pristine_inputs(run)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, baseline.interrupted)
    (out / "processes").mkdir()
    (out / "collector.pid").write_text(str(os.getpid()) + "\n")
    with (out / "actions.jsonl").open("x", buffering=1) as ledger:
        for index, (tag, items) in enumerate(processes(run["cases"])):
            if (out / "STOP").exists() or shutil.disk_usage(out).free < 5 * 1024**3:
                raise RuntimeError("Stop request or less than 5 GiB free; preserving the partial series")
            directory = out / "processes" / tag
            directory.mkdir()
            for name in ("appdb", "modules", "tmp"):
                (directory / name).mkdir()
            config = directory / "crystal.conf"
            config.write_text(config_text(run, directory))
            (directory / "stdin.sql").write_text(workload(items))
            env = dict(run["inherited_environment"], LC_ALL="C",
                       CRYSTAL_CONFIG=str(config), CRYSTAL_DATA_DIR=run["data"],
                       CRYSTAL_DEVICE_NAME=run["device"], CRYSTAL_PCUDA_MANIFEST=run["pch_manifest"],
                       CRYSTAL_JIT_OVERLAP_EXPERIMENT="on", ACPP_ADAPTIVITY_LEVEL="1",
                       ACPP_ALLOCATION_TRACKING="1", ACPP_APPDB_DIR=str(directory / "appdb"),
                       TMPDIR=str(directory / "tmp"))
            env.pop("PERF_READY_FD", None)
            argv = baseline.timed_command([Path(run["build"]) / "db_cli"],
                                          directory / "native.time.json", directory / "stderr.txt")
            # Keep diagnostics in their query's ordered transcript; native wall stays separate.
            argv[2] = argv[2].replace('2>"$errors"', "2>&1")
            budget = 120 + sum(item["case"]["timeout_sec"] for item in items)
            record = dict(index=index, directory=str(directory.relative_to(out)), tag=tag, items=items,
                          argv=argv, timeout_budget_sec=budget,
                          watchdog="Whole-process bound: 120 s startup +sum of statement budgets.",
                          environment={k: v for k, v in env.items() if k.startswith(
                              ("CRYSTAL_", "ACPP_", "HIP_", "HSA_", "ROCM_")) or
                              k in ("PATH", "LD_LIBRARY_PATH", "LC_ALL", "TMPDIR")},
                          started_utc=stamp(), before=baseline.native_snapshot())
            archive = ["zstd", "-q", "-1", "-T1", "-c"]
            record["stdout_archive_argv"] = archive
            write(directory / "command.json", record)
            (directory / "command.bash").write_text(
                shlex.join(["env", *(f"{k}={v}" for k, v in record["environment"].items()), *argv])
                + " < " + shlex.quote(str(directory / "stdin.sql"))
                + " | " + shlex.join(archive) + " > "
                + shlex.quote(str(directory / "stdout.txt.zst")) + "\n")
            interrupted = None
            timed_out = False
            with (directory / "stdin.sql").open("rb") as stdin, (
                    directory / "stdout.txt.zst").open("xb") as stdout, (
                    directory / "timer.stderr").open("wb") as stderr, (
                    directory / "archive.stderr").open("wb") as errors:
                compressor = subprocess.Popen(archive, stdin=subprocess.PIPE, stdout=stdout, stderr=errors)
                child = subprocess.Popen(argv, cwd=ROOT, env=env, stdin=stdin,
                                         stdout=compressor.stdin, stderr=stderr, start_new_session=True)
                compressor.stdin.close()
                try:
                    rc = child.wait(timeout=budget)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    rc = baseline.stop_child(child)
                except BaseException as error:
                    interrupted = repr(error)
                    rc = baseline.stop_child(child)
                compressor_rc = compressor.wait(timeout=120)
            record.update(returncode=rc, timed_out=timed_out, interrupted=interrupted,
                          compressor_returncode=compressor_rc, finished_utc=stamp(),
                          after=baseline.native_snapshot())
            write(directory / "process.json", record)
            ledger.write(json.dumps({k: record[k] for k in
                         ("index", "tag", "returncode", "timed_out", "interrupted",
                          "compressor_returncode", "started_utc", "finished_utc")}) + "\n")
            print(f"{index+1}/67 {tag}: rc={rc}, timeout={timed_out}", flush=True)
            if timed_out or interrupted or compressor_rc or rc:
                raise RuntimeError("Process/archive failed; no replacement SQL executions will be started")
            # Do not parse timings, answers, or traces while collection is active.
    baseline.ensure_pristine_inputs(run)
    write(out / "collection-complete.json", dict(processes=67, scheduled_attempts=330,
                                               finished_utc=stamp(), preserved_inputs=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--build", type=Path, default=ROOT / "build/pcuda-release")
    prep.add_argument("--data", type=Path, default=ROOT / "data/ssb/sf10")
    prep.add_argument("--fallback-manifest", type=Path)
    collect_parser = sub.add_parser("collect")
    collect_parser.add_argument("--series", type=Path, required=True)
    args = parser.parse_args()
    (prepare if args.action == "prepare" else collect)(args)


if __name__ == "__main__":
    main()
