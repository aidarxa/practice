#!/usr/bin/env python3
"""Remote sequential display-window collection; no oracle or Python query timer."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tail(path):
    if not path.exists():
        return b""
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 262144))
        return stream.read()


def no_engines():
    for path in Path("/proc").glob("[0-9]*"):
        try:
            name = (path / "comm").read_text().strip()
            state = (path / "stat").read_text().rsplit(")", 1)[1].split()[0]
            if name in ("db_cli", "heavydb", "heavysql") and state not in ("Z", "X"):
                raise RuntimeError(f"Existing engine/client: {path.name} {name}")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue


def requests(directory, commands):
    lines = []
    for index, (text, timeout_ms) in enumerate(commands):
        source = directory / f"request-{index}.sql"
        source.write_text(text.rstrip() + "\n", encoding="utf-8")
        lines.append(f"{index}\t{timeout_ms}\t{source}\n")
    (directory / "requests.tsv").write_text("".join(lines), encoding="utf-8")


def db_environment(root, data_dir):
    env = dict(os.environ, LC_ALL="C", TZ="UTC", TERM="dumb",
               CRYSTAL_DATA_DIR=str(data_dir))
    env["PATH"] = f"{root}/toolchain/bin:/usr/lib/llvm-17/bin:/usr/local/cuda-13.1/bin:" + env["PATH"]
    env["LD_LIBRARY_PATH"] = f"{root}/toolchain/lib:/usr/local/cuda-13.1/lib64"
    forbidden = [key for key in env if key.startswith(("CRYSTAL_", "ACPP_", "HIPSYCL_"))
                 and key != "CRYSTAL_DATA_DIR"]
    if forbidden:
        raise RuntimeError("Unexpected environment overrides: " + repr(forbidden))
    return env


def prepare(root, repo, out, timer, data_dir):
    no_engines()
    sys.path.insert(0, str(repo / "test/olap_compare_bench"))
    import workload
    cases = workload.cases()
    if len(cases) != 66 or sum(c["class_id"] == "07_ssb_standard" for c in cases) != 13:
        raise RuntimeError("Unexpected corpus")
    manifest = (data_dir / "dataset.manifest").read_text()
    if "\nscale\t20\n" not in manifest:
        raise RuntimeError("This series requires the user-selected native SF20 dataset")
    table_rows = {line.split("\t")[1]: int(line.split("\t")[2])
                  for line in manifest.splitlines() if line.startswith("table\t")}
    out.mkdir(parents=True, exist_ok=False)
    inventory = out / "inventory"
    inventory.mkdir()
    protected = [repo / "olap_bench/manifest.json", repo / "olap_bench/METHODOLOGY.md",
                 repo / "olap_bench/tools/client_output_timer.cpp",
                 repo / "test/olap_compare_bench/workload.py",
                 repo / "test/pcuda_stage0/native_timing.py",
                 root / "build/db-cli/db_cli", root / "build/db-cli/CMakeCache.txt",
                 root / "build/db-cli/compile_commands.json",
                 root / "build/db-cli/pcuda-jit/toolchain.manifest",
                 root / "build/db-cli/pcuda-jit/toolchain.manifest.dryrun.json",
                 root / "build/db-cli/pcuda-jit/jit_headers.pch",
                 data_dir / "dataset.manifest", timer, timer.with_suffix(".cpp"),
                 root / "tools/METHODOLOGY_sf20_display1000.md", Path(__file__).resolve()]
    protected += sorted({repo / "olap_bench" / c["path"] for c in cases})
    hashes = {}
    for source in protected:
        relative = source.relative_to(root) if source.is_relative_to(root) else Path("external") / source.name
        target = inventory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        hashes[str(source)] = digest(source)
    for name, argv in {
        "kernel": ["uname", "-a"], "cpu": ["lscpu"], "memory": ["free", "-b"],
        "gpu": ["nvidia-smi", "-q"], "disk": ["df", "-B1", str(root)],
        "packages": ["dpkg-query", "-W"], "source-status": ["git", "-C", str(repo), "status", "--short"],
        "source-head": ["git", "-C", str(repo), "rev-parse", "HEAD"],
    }.items():
        result = subprocess.run(argv, capture_output=True, check=True)
        (inventory / f"{name}.stdout").write_bytes(result.stdout)
        (inventory / f"{name}.stderr").write_bytes(result.stderr)
    (inventory / "swaps.txt").write_bytes(Path("/proc/swaps").read_bytes())
    batches = []
    for tag, items in workload.schedule(cases):
        directory = out / tag
        directory.mkdir()
        commands = [(r"\limit 1000", 10000), (r"\dump off", 10000), (r"\timing on", 10000)]
        commands += [(i["case"]["sql"].rstrip(";") + ";", i["case"]["timeout_sec"] * 1000)
                     for i in items]
        requests(directory, commands)
        (directory / "ready.marker").write_bytes(b"crystal> ")
        batches.append(dict(tag=tag, items=items, setup_requests=3))
    env = db_environment(root, data_dir)
    write(out / "series.json", dict(
        prepared_utc=stamp(), engine="db_cli", variant="star", cases=cases, batches=batches,
        scale=20, data_dir=str(data_dir), table_rows=table_rows,
        profile="client-display-window-v1", metric="client_display_ms", output_row_limit=1000,
        effective_methodology=str(root / "tools/METHODOLOGY_sf20_display1000.md"),
        display_selection="stock last 1000 rows; no SQL LIMIT added",
        summary_scope="CPU result requested by the stock display-window fetch, not the complete CPU payload",
        planned_attempts=330, planned_instances=67, protected_sha256=hashes,
        repo=str(repo), root=str(root), timer=str(timer),
        environment={k: env[k] for k in ("LC_ALL", "TZ", "TERM", "PATH", "LD_LIBRARY_PATH", "CRYSTAL_DATA_DIR")},
        timing_model="pcuda-modules-overlap-exp-v1",
        device_jit_cache="ordinary persistent state surviving aborted full-output series; not cleared",
        primary="steady_clock: before SQL write -> complete requested display output written and client ready; no fsync",
        download_policy="after all engine batches, no per-query acknowledgement",
        correctness="deferred-host-only-after-user-shutdown", source_sql_preexecuted=False))
    print(f"PREPARED {out}: 66 expressions, 67 instances, 330 planned attempts", flush=True)


def command(series, directory):
    repo = Path(series["repo"])
    sys.path.insert(0, str(repo / "test/pcuda_stage0"))
    from native_timing import timed_command
    argv = [series["timer"], "--out", str(directory), "--plan", str(directory / "requests.tsv"),
            "--marker", str(directory / "ready.marker"), "--metric", series["metric"], "--",
            str(Path(series["root"]) / "build/db-cli/db_cli")]
    return timed_command(argv, directory / "process.time.json", directory / "observer.stderr")


def execution_records(directory, batch):
    events_path = directory / "client-events.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines()] if events_path.exists() else []
    measured = {e["index"]: e for e in events if e["event"] == "request"}
    records, previous_ok = [], True
    for position, item in enumerate(batch["items"]):
        index = position + batch["setup_requests"]
        event = measured.get(index)
        raw = directory / f"response-{index}.raw"
        data = tail(raw)
        outcome = "not-executed"
        if event:
            outcome = "incomplete-output"
            if not event["complete"] and "deadline" in event.get("error", ""):
                outcome = "timeout"
            elif event["complete"]:
                outcome = "query-error" if b"[ERROR]" in data else "executed"
        row = dict(case_id=item["case"]["id"], query_id=item["case"]["query_id"],
                   statement_index=item["case"]["statement_index"], phase=item["phase"],
                   position=position + 1, outcome=outcome,
                   temperature_status="repeat-after-error" if item["phase"].startswith("hot") and not previous_ok else item["phase"],
                   client_display_ms=event.get("client_display_ms") if event else None,
                   output_bytes=event.get("output_bytes", 0) if event else 0,
                   output_row_limit=1000,
                   summary_scope="requested-display-window",
                   response_file=str(raw.relative_to(directory.parent)),
                   correctness="deferred-host-only-after-user-shutdown")
        for field, pattern in {
            "requested_result_ms": rb"Total query time: ([0-9.]+) ms",
            "generated_execute_ms": rb"Generated execute time: ([0-9.]+) ms",
            "fetch_ms": rb"Result materialization/fetch time: ([0-9.]+) ms",
            "rows_returned": rb"Rows returned: ([0-9]+)",
            "rows_shown": rb"Rows shown: ([0-9]+)",
        }.items():
            found = re.findall(pattern, data)
            row[field] = (int(found[-1]) if field.startswith("rows_") else float(found[-1])) if found else None
        if row["rows_shown"] is None and row["rows_returned"] is not None:
            row["rows_shown"] = min(row["rows_returned"], 1000)
        # A stock display-window fetch is not a measurement of the complete CPU payload.
        row["summary_ms"] = None
        models = re.findall(rb"Timing model: ([^\r\n]+)", data)
        row["timing_model"] = models[-1].decode() if models else None
        counters = re.findall(rb"Module events: ([^\r\n]+)", data)
        row["module_events"] = counters[-1].decode() if counters else None
        errors = re.findall(rb"\[ERROR\] ([^\r\n]+)", data)
        row["error"] = errors[-1].decode(errors="replace") if errors else event.get("error") if event else None
        records.append(row)
        previous_ok = previous_ok and outcome == "executed"
    return records


def collect(out, start, stop):
    series = json.loads((out / "series.json").read_text())
    env = db_environment(Path(series["root"]), Path(series["data_dir"]))
    batches = series["batches"]
    for batch in batches[start:stop]:
        no_engines()
        directory = out / batch["tag"]
        if (directory / "command.json").exists():
            raise RuntimeError("Refusing to rerun an already started batch: " + batch["tag"])
        argv = command(series, directory)
        write(directory / "command.json", dict(argv=argv, cwd=series["repo"], environment=series["environment"],
                                               started_utc=stamp(), items=batch["items"]))
        with (directory / "observer.stdout").open("xb") as stdout:
            result = subprocess.run(argv, cwd=series["repo"], env=env, stdout=stdout)
        no_engines()
        records = execution_records(directory, batch)
        write(directory / "records.json", records)
        write(directory / "process.json", dict(returncode=result.returncode, finished_utc=stamp()))
        failures = [r for r in records if r["outcome"] != "executed"]
        print(batch["tag"] + ": " + repr(dict(Counter(r["outcome"] for r in records))), flush=True)
        for row in failures:
            print("ATTEMPT_FAILURE " + json.dumps(row, ensure_ascii=False), flush=True)
        # A genuine timing/config mismatch is not silently repaired or treated as a SQL refusal.
        bad = [r for r in records if r["outcome"] == "executed" and
               (r["timing_model"] != series["timing_model"] or r["client_display_ms"] is None
                or r["rows_shown"] is None or r["rows_shown"] > series["output_row_limit"])]
        if bad:
            raise RuntimeError("Reported timing model differs from agreed configuration")
    if all((out / b["tag"] / "process.json").exists() for b in batches):
        records = [r for b in batches for r in json.loads((out / b["tag"] / "records.json").read_text())]
        write(out / "attempts.json", records)
        changes = [p for p, expected in series["protected_sha256"].items() if digest(Path(p)) != expected]
        write(out / "collection-complete.json", dict(
            finished_utc=stamp(), planned_attempts=330, records=len(records),
            outcomes=dict(Counter(r["outcome"] for r in records)), input_changes=changes,
            correctness="deferred-host-only-after-user-shutdown"))
        print("ENGINE_COLLECTION_COMPLETE " + str(out), flush=True)
        if changes:
            raise RuntimeError("Protected inputs changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "collect"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--timer", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    args = parser.parse_args()
    if args.action == "prepare":
        if not all((args.root, args.repo, args.timer, args.data_dir)):
            parser.error("prepare needs --root, --repo, --timer and --data-dir")
        prepare(args.root.resolve(), args.repo.resolve(), args.out.resolve(), args.timer.resolve(),
                args.data_dir.resolve())
    else:
        collect(args.out.resolve(), args.start, args.stop)


if __name__ == "__main__":
    main()
