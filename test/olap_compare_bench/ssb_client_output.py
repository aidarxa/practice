#!/usr/bin/env python3
"""ClickHouse Star: 13 first+3 blocks and one session, native full-output timer."""
import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess

import run
import resident
import ssb_defaults as ch
import workload

PROFILE = "client-full-output-v1"


def interactive_client(prompt, comment):
    return ch.client() + [
        "--interactive", "--multiline", "--prompt", prompt,
        "--format", "TabSeparatedWithNames", "--progress=off", "--progress-table=off",
        "--highlight=0", "--disable_suggestion", "--history_file=/dev/null",
        "--log_comment", comment,
    ]


def prepare_requests(directory, items):
    plan = []
    for index, item in enumerate(items):
        case = item["case"]
        sql = (f"/* {run.PREFIX}{index}__ */\n" + case["sql"].strip().rstrip(";") +
               f"\nSETTINGS max_execution_time={case['timeout_sec']};\n")
        source = directory / f"request-{index}.sql"
        source.write_text(sql)
        plan.append(f"{index}\t{case['timeout_sec'] * 1000 + 5000}\t{source}\n")
    (directory / "requests.tsv").write_text("".join(plan))


def extract(directory, items):
    events = [json.loads(line) for line in (directory / "client-events.jsonl").read_text().splitlines()]
    measured = {e["index"]: e for e in events if e["event"] == "request"}
    server = {}
    for line in (directory / "query-log.jsonl").read_text().splitlines():
        event = json.loads(line)
        match = re.search(re.escape(run.PREFIX) + r"(\d+)__", event["query"])
        if match and event["type"] != "QueryStart":
            server[int(match[1])] = event
    records = []
    previous_ok = True
    for index, item in enumerate(items):
        event, native = server.get(index), measured.get(index)
        outcome = "not-executed"
        if native is not None:
            outcome = "incomplete-output"
            if not native["complete"] and "deadline" in native.get("error", ""):
                outcome = "timeout"
            elif native["complete"] and event:
                outcome = "executed" if event["type"] == "QueryFinish" and not event["exception_code"] else "query-error"
        if event and int(event["exception_code"]) == 159:
            outcome = "timeout"
        phase = item["phase"]
        raw = directory / f"response-{index}.raw"
        message = raw.read_bytes() if raw.exists() else b""
        elapsed = re.findall(rb"Elapsed:\s*([0-9.]+)\s*sec\.", message)
        row = dict(query_id=item["case"]["query_id"], phase=phase, position=index + 1,
                   temperature_status="repeat-after-error" if phase.startswith("hot") and not previous_ok else phase,
                   outcome=outcome, client_full_output_ms=native.get("client_full_output_ms") if native else None,
                   summary_ms=None, client_reported_elapsed_ms=float(elapsed[-1]) * 1000 if elapsed else None,
                   server_query_log_ms=event["query_duration_ms"] if event else None,
                   result_rows=event["result_rows"] if event else None,
                   query_cache_usage=event["query_cache_usage"] if event else None,
                   output_bytes=native.get("output_bytes") if native else 0,
                   response_file=str(raw), profile=PROFILE, independent_correctness="skipped-user-request")
        records.append(row)
        previous_ok = previous_ok and outcome == "executed"
    return records


def write_tables(out, records, cases):
    with (out / "attempts.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary, session = [], []
    for case in cases:
        group = [r for r in records if r["query_id"] == case["query_id"] and r["phase"] != "session-first"]
        row = dict(query_id=case["query_id"], summary_ms=None)
        row.update({r["phase"] + "_ms": r["client_full_output_ms"] if r["outcome"] == "executed" else None for r in group})
        hot = [r["client_full_output_ms"] for r in group if r["temperature_status"].startswith("hot") and r["outcome"] == "executed"]
        row.update(hot_median_ms=statistics.median(hot) if len(hot) == 3 else None,
                   hot_min_ms=min(hot) if hot else None, hot_max_ms=max(hot) if hot else None)
        summary.append(row)
        session.extend(r for r in records if r["query_id"] == case["query_id"] and r["phase"] == "session-first")
    for name, rows in (("summary.csv", summary), ("long-session.csv", session)):
        with (out / name).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def collect(out, timer):
    run.no_engines()
    out.mkdir(parents=True, exist_ok=False)
    inventory = out / "inventory"
    inventory.mkdir()
    cases = [c for c in workload.cases() if c["class_id"] == "07_ssb_standard"]
    if len(cases) != 13:
        raise RuntimeError("Expected 13 SSB")
    sources = [Path(__file__), Path(ch.__file__), Path(run.__file__), Path(resident.__file__),
               Path(workload.__file__), workload.ROOT / "olap_bench/tools/client_output_timer.cpp",
               workload.ROOT / "olap_bench/METHODOLOGY.md", workload.ROOT / "timing.md",
               workload.ROOT / "olap_bench/manifest.json"]
    sources += [workload.ROOT / "olap_bench" / c["path"] for c in cases]
    configs = [ch.SERVER_CONFIG, run.CONFIG, Path("/etc/clickhouse-server/users.xml")]
    configs += list(ch.SERVER_CONFIG.parent.glob("config.d/*.xml")) + list(ch.SERVER_CONFIG.parent.glob("users.d/*.xml"))
    hashes = {str(p): run.digest(p) for p in sources + configs + [timer, Path("/usr/bin/clickhouse")]}
    for source in sources:
        shutil.copyfile(source, inventory / source.name)
    shutil.copyfile(ch.SERVER_CONFIG, inventory / "server-config.xml")
    shutil.copytree(ch.SERVER_CONFIG.parent / "config.d", inventory / "server-config.d")
    run.write(out / "series.json", dict(
        prepared_utc=run.stamp(), profile=PROFILE, instances=14, planned_attempts=65,
        engine="clickhouse", variant="star", database=ch.DATABASE, cases=cases,
        protected_sha256=hashes, timer=str(timer),
        primary="steady_clock: before SQL write -> all client output written + ready prompt; no fsync",
        secondary="Interactive Elapsed and query_log server interval, not CPU-ready summary",
        cold="First SQL after ordinary server/client restart; OS/persistent caches untouched",
        presentation="Stock interactive client via PTY, TSV data, raw combined stdout/stderr including query rendering and prompt",
        validation="skipped-user-request", source_sql_preexecuted=False,
    ))
    for label, argv in {"cpu": ["lscpu"], "memory": ["free", "-b"], "kernel": ["uname", "-a"],
                        "version": [run.CLIENT, "--version"], "compiler": ["g++", "--version"]}.items():
        data = subprocess.run(argv, capture_output=True, check=True)
        (inventory / (label + ".stdout")).write_bytes(data.stdout)
        (inventory / (label + ".stderr")).write_bytes(data.stderr)
    records = []
    (out / "answers").mkdir()
    for tag, items in workload.schedule(cases):
        run.no_engines()
        directory = out / tag
        directory.mkdir()
        prepare_requests(directory, items)
        prompt = "__FULL_OUTPUT_" + hashlib.sha256((out.name + tag).encode()).hexdigest()[:24] + "__"
        (directory / "ready.marker").write_bytes(b"\x1b[?2004h" + prompt.encode() + b" :) ")
        comment = out.name + "-" + tag
        argv = [str(timer), "--out", str(directory), "--plan", str(directory / "requests.tsv"),
                "--marker", str(directory / "ready.marker"), "--", *interactive_client(prompt, comment)]
        info = dict(tag=tag, items=items, argv=argv, started_utc=run.stamp())
        process, server_argv = ch.server(directory)
        try:
            ch.metadata(directory)
            extra = subprocess.run(ch.client("SELECT name,value,changed FROM system.settings WHERE name IN "
                                             "('max_result_rows','max_result_bytes','result_overflow_mode') "
                                             "ORDER BY name FORMAT JSONEachRow"),
                                   capture_output=True, text=True, check=True)
            (directory / "result-settings.jsonl").write_text(extra.stdout)
            settings = {r["name"]: r["value"] for r in map(json.loads, extra.stdout.splitlines())}
            if settings["max_result_rows"] != "0" or settings["max_result_bytes"] != "0":
                raise RuntimeError("Installed result limits could truncate output")
            before = resident.swap_snapshot()
            command = ch.native_command(directory, argv)
            info.update(server_argv=server_argv, native_process_argv=command)
            run.write(directory / "command.json", info)
            with (directory / "observer.stdout").open("xb") as stdout:
                child = subprocess.Popen(command, stdout=stdout, stderr=subprocess.PIPE,
                                         env=dict(os.environ, TERM="dumb", LC_ALL="C", TZ="UTC"),
                                         start_new_session=True)
                try:
                    _, errors = child.communicate(timeout=180 + sum(i["case"]["timeout_sec"] + 5 for i in items))
                    info.update(returncode=child.returncode, whole_process_timeout=False)
                except subprocess.TimeoutExpired:
                    run.stop(child)
                    _, errors = child.communicate()
                    info.update(returncode=child.returncode, whole_process_timeout=True)
                (directory / "launcher.stderr").write_bytes(errors)
            after = resident.swap_snapshot()
            info.update(swap_before=before, swap_after=after, swap_observed=before != after)
            logs = subprocess.run(ch.client() + ["--multiquery", "--query", ch.log_sql(comment)],
                                  capture_output=True, timeout=60, check=True)
            (directory / "query-log.jsonl").write_bytes(logs.stdout)
            (directory / "query-log.stderr").write_bytes(logs.stderr)
        finally:
            run.stop(process, ch.SERVER_CONFIG.parent)
            info["finished_utc"] = run.stamp()
            run.write(directory / "process.json", info)
        run.no_engines()
        batch = extract(directory, items)
        run.write(directory / "records.json", batch)
        records.extend(batch)
        for record in batch:
            target = out / "answers" / (record["query_id"] + ".client.txt")
            if record["outcome"] == "executed" and not target.exists():
                shutil.copyfile(record["response_file"], target)
        print(tag + ": " + ", ".join(f"{r['query_id']}/{r['phase']}={r['client_full_output_ms']} ms ({r['outcome']})" for r in batch), flush=True)
    run.write(out / "attempts.json", records)
    write_tables(out, records, cases)
    mismatches = [p for p, h in hashes.items() if run.digest(p) != h]
    run.write(out / "collection-complete.json", dict(
        completed_utc=run.stamp(), attempts=len(records), instances=14,
        outcomes=dict(Counter(r["outcome"] for r in records)), input_mismatches=mismatches,
        profile=PROFILE, validation="skipped-user-request"))
    if mismatches:
        raise RuntimeError("Protected inputs changed")
    run.no_engines()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timer", type=Path, required=True)
    args = parser.parse_args()
    with Path("/var/lib/clickhouse/.olap-diagnostic.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect(args.out.resolve(), args.timer.resolve())


if __name__ == "__main__":
    main()
