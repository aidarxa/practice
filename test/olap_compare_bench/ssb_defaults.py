#!/usr/bin/env python3
"""One ClickHouse Star SSB diagnostic: installed config, restart, first +3 repeats."""
import argparse
from collections import Counter
import csv
from decimal import Decimal
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import socket
import statistics
import subprocess
import time

import run
import resident
import workload


SERVER_CONFIG = Path("/etc/clickhouse-server/config.xml")
DATABASE = "ssb_sf10"
PORT = 9000
PROFILE = "clickhouse-star-installed-defaults-restart-v1"
SETTINGS = (
    "max_threads", "max_memory_usage", "use_query_cache", "join_algorithm",
    "compile_expressions", "compile_aggregate_expressions", "use_uncompressed_cache",
    "max_bytes_before_external_group_by", "max_bytes_before_external_sort",
    "max_bytes_ratio_before_external_group_by", "max_bytes_ratio_before_external_sort",
    "log_queries", "log_query_settings",
)


def client(query=None):
    argv = [run.CLIENT, "--config-file", str(run.CONFIG), "--host", "127.0.0.1",
            "--port", str(PORT), "--database", DATABASE]
    return argv if query is None else argv + ["--query", query]


def server(directory):
    argv = ["runuser", "-u", "clickhouse", "--", run.SERVER,
            "--config-file", str(SERVER_CONFIG)]
    with (directory / "server-launcher.log").open("xb") as output:
        process = subprocess.Popen(argv, cwd="/var/lib/clickhouse", stdout=output,
                                   stderr=output, start_new_session=True)
    try:
        # Readiness deadline only; never used as a query performance timer.
        deadline = time.monotonic() + 120
        while True:
            if process.poll() is not None:
                raise RuntimeError("Installed server exited during startup; see server-launcher.log")
            try:
                with socket.create_connection(("127.0.0.1", PORT), timeout=0.25):
                    return process, argv
            except OSError:
                if time.monotonic() >= deadline:
                    raise RuntimeError("Installed server readiness timeout")
                time.sleep(0.1)
    except BaseException:
        run.stop(process, SERVER_CONFIG.parent)
        raise


def metadata(directory):
    selected = ",".join(repr(name) for name in SETTINGS)
    queries = {
        "effective-settings": "SELECT name,value,changed FROM system.settings WHERE name IN (" +
                              selected + ") ORDER BY name FORMAT JSONEachRow",
        "tables": "SELECT name,engine,total_rows,total_bytes,create_table_query FROM system.tables "
                  f"WHERE database='{DATABASE}' ORDER BY name FORMAT JSONEachRow",
        "columns": "SELECT table,name,type,position FROM system.columns "
                   f"WHERE database='{DATABASE}' ORDER BY table,position FORMAT JSONEachRow",
        "server-settings": "SELECT name,value FROM system.server_settings WHERE name IN "
                           "('max_server_memory_usage','max_server_memory_usage_to_ram_ratio',"
                           "'mark_cache_size','uncompressed_cache_size') ORDER BY name FORMAT JSONEachRow",
    }
    data = {}
    for label, sql in queries.items():
        result = subprocess.run(client(sql), capture_output=True, check=True, text=True, timeout=60)
        (directory / (label + ".jsonl")).write_text(result.stdout)
        data[label] = [json.loads(line) for line in result.stdout.splitlines()]
    wanted = json.loads((run.DATA / "completion.json").read_text())["row_counts"]
    actual = data["tables"]
    if {r["name"] for r in actual} != set(wanted):
        raise RuntimeError("Expected exactly the five imported Star tables")
    if any(not r["engine"].endswith("MergeTree") or int(r["total_rows"]) != wanted[r["name"]]
           for r in actual):
        raise RuntimeError("Expected complete imported MergeTree tables; refusing SQL")
    return data


def native_command(directory, argv):
    return [
        "bash", "-c",
        'TIMEFORMAT=\'{"wall_s":%6R,"user_s":%6U,"system_s":%6S}\'; '
        'timer=$1; shift; { time "$@"; } 2>"$timer"',
        "native-client", str(directory / "process.time"),
        "bash", "-c", 'errors=$1; shift; exec "$@" 2>"$errors"',
        "client-stderr", str(directory / "stderr.log"), *argv,
    ]


def log_sql(comment):
    return (
        "SYSTEM FLUSH LOGS; SELECT query_id,type,query_duration_ms,exception_code,exception,"
        "read_rows,result_rows,memory_usage,peak_threads_usage,query_cache_usage,ProfileEvents,query "
        "FROM system.query_log WHERE is_initial_query=1 AND log_comment=" + repr(comment) +
        " ORDER BY event_time_microseconds FORMAT JSONEachRow"
    )


def records(directory, case, timed_out):
    """Read native times and execution metadata, not SQL result values."""
    times = re.findall(r"(?m)^([0-9]+(?:\.[0-9]+)?)\r?$",
                       (directory / "stderr.log").read_text())
    events = {}
    for line in (directory / "query-log.jsonl").read_text().splitlines():
        event = json.loads(line)
        found = re.search(re.escape(run.PREFIX) + r"(\d+)__", event["query"])
        if found and event["type"] != "QueryStart":
            events[int(found[1])] = event
    result = []
    previous_ok = True
    for index in range(4):
        event = events.get(index)
        seconds = times[index] if index < len(times) else None
        outcome = "timeout" if timed_out else "not-executed"
        if event is not None:
            outcome = "executed" if event["type"] == "QueryFinish" and not event["exception_code"] else "query-error"
            if int(event["exception_code"]) == 159:
                outcome = "timeout"
            if outcome == "executed" and seconds is None:
                outcome = "missing-native-timer"
        phase = "cold" if index == 0 else f"hot{index}"
        result.append(dict(
            query_id=case["query_id"], phase=phase,
            temperature_status=phase if previous_ok else "repeat-after-error",
            outcome=outcome, native_seconds=seconds,
            timing_ms=float(Decimal(seconds) * 1000) if seconds is not None else None,
            server_query_log_ms=event["query_duration_ms"] if event else None,
            result_rows=event["result_rows"] if event else None,
            query_cache_usage=event["query_cache_usage"] if event else None,
            profile=PROFILE, independent_correctness="skipped-user-request",
        ))
        previous_ok = previous_ok and outcome == "executed"
    return result


def save_answer(directory, out, case, extracted):
    """Preserve the first complete native answer, without parsing/comparing cells."""
    successful = next((i for i, record in enumerate(extracted) if record["outcome"] == "executed"), None)
    if successful is None:
        return
    text = (directory / "stdout.log").read_bytes()
    pattern = rb"(?m)^/\* " + re.escape(run.PREFIX.encode()) + rb"(\d+)__ \*/\r?\n"
    bounds = list(re.finditer(pattern, text))
    for index, bound in enumerate(bounds):
        if int(bound[1]) != successful:
            continue
        end = bounds[index + 1].start() if index + 1 < len(bounds) else len(text)
        start = text.find(b";\n", bound.end(), end)
        if start < 0:
            raise RuntimeError("Missing complete SQL echo before the saved answer")
        (out / "answers" / (case["query_id"] + ".tsv")).write_bytes(text[start + 2:end].lstrip(b"\n"))
        return
    raise RuntimeError("Missing native answer boundary")


def collect(out):
    run.no_engines()
    # Existing paths are never resumed/replayed by this bounded diagnostic.
    out.mkdir(parents=True, exist_ok=False)
    (out / "answers").mkdir()
    inventory = out / "inventory"
    inventory.mkdir()
    configs = [SERVER_CONFIG, run.CONFIG, Path("/etc/clickhouse-server/users.xml")]
    configs += list(SERVER_CONFIG.parent.glob("config.d/*.xml"))
    configs += list(SERVER_CONFIG.parent.glob("users.d/*.xml"))
    cases = [case for case in workload.cases() if case["class_id"] == "07_ssb_standard"]
    if len(cases) != 13:
        raise RuntimeError("Expected exactly 13 SSB expressions")
    sources = [Path(__file__), Path(run.__file__), Path(workload.__file__), Path(resident.__file__),
               workload.ROOT / "olap_bench/METHODOLOGY.md", workload.ROOT / "olap_bench/manifest.json"]
    sources += [workload.ROOT / "olap_bench" / case["path"] for case in cases]
    for source in sources:
        shutil.copyfile(source, inventory / source.name)
    shutil.copyfile(SERVER_CONFIG, inventory / "server-config.xml")
    shutil.copytree(SERVER_CONFIG.parent / "config.d", inventory / "server-config.d")
    # Authentication files are only hashed above, never copied into public evidence.
    run.write(out / "series.json", dict(
        prepared_utc=run.stamp(), profile=PROFILE, database=DATABASE, cases=cases,
        instances=13, planned_attempts=52, long_session=False, default_server_config=str(SERVER_CONFIG),
        config_sha256={str(path): run.digest(path) for path in configs},
        source_sha256={str(path): run.digest(path) for path in sources},
        binary_sha256=run.digest("/usr/bin/clickhouse"),
        cold="First workload SQL after ordinary restart of the already imported database. Not immediately after import.",
        caches="No manual drop or preload. OS caches persist between instances. Query result cache retains installed default.",
        timing="clickhouse-client --time, seconds; process wall/user/system separately from native Bash time.",
        summary="Comparable direct SQL-to-CPU-ready summary is not measured; native server elapsed is reported.",
        validation="skipped-user-request; no oracle or cross-engine checks",
        safety="Only manifest max_execution_time, connection, output and log_comment options; no resource/JOIN/cache overrides.",
    ))
    for label, argv in {
        "cpu": ["lscpu"], "memory": ["free", "-b"], "kernel": ["uname", "-a"],
        "version": [run.CLIENT, "--version"], "disk": ["df", "-h", str(out)],
    }.items():
        captured = subprocess.run(argv, capture_output=True, check=True)
        (inventory / (label + ".stdout")).write_bytes(captured.stdout)
        (inventory / (label + ".stderr")).write_bytes(captured.stderr)
    all_records = []
    for case in cases:
        run.no_engines()
        directory = out / case["query_id"]
        directory.mkdir()
        items = [dict(case=case, sql=case["sql"]) for _ in range(4)]
        (directory / "stdin.sql").write_text(run.query_input(items, "clickhouse"))
        process, server_argv = server(directory)
        info = dict(query_id=case["query_id"], started_utc=run.stamp(), server_argv=server_argv)
        try:
            metadata(directory)
            before = resident.swap_snapshot()
            comment = out.name + "-" + case["query_id"]
            argv = client() + ["--multiquery", "--echo", "--ignore-error", "--time",
                               "--format", "TabSeparatedWithNames", "--log_comment", comment]
            command = native_command(directory, argv)
            info.update(argv=argv, timed_argv=command)
            run.write(directory / "command.json", info)
            with (directory / "stdin.sql").open("rb") as stdin, (directory / "stdout.log").open("xb") as stdout:
                child = subprocess.Popen(command, stdin=stdin, stdout=stdout, stderr=subprocess.PIPE,
                                         env=dict(os.environ, LC_ALL="C", TZ="UTC"), start_new_session=True)
                try:
                    _, errors = child.communicate(timeout=30 + 4 * case["timeout_sec"])
                    info.update(returncode=child.returncode, timed_out=False)
                except subprocess.TimeoutExpired:
                    run.stop(child)
                    _, errors = child.communicate()
                    info.update(returncode=child.returncode, timed_out=True)
                (directory / "client-launcher.stderr").write_bytes(errors)
            after = resident.swap_snapshot()
            info.update(swap_before=before, swap_after=after, swap_observed=before != after)
            query = subprocess.run(client() + ["--multiquery", "--query", log_sql(comment)],
                                   capture_output=True, timeout=60)
            (directory / "query-log.jsonl").write_bytes(query.stdout)
            (directory / "query-log.stderr").write_bytes(query.stderr)
            info["query_log_returncode"] = query.returncode
        finally:
            run.stop(process, SERVER_CONFIG.parent)
            info["finished_utc"] = run.stamp()
            run.write(directory / "process.json", info)
        run.no_engines()
        if info["query_log_returncode"]:
            raise RuntimeError("Query log unavailable; preserving attempts without replay")
        extracted = records(directory, case, info["timed_out"])
        run.write(directory / "records.json", extracted)
        save_answer(directory, out, case, extracted)
        all_records.extend(extracted)
        print(case["query_id"] + ": " + ", ".join(
            f"{r['phase']}={r['timing_ms']} ms ({r['outcome']})" for r in extracted), flush=True)
    run.write(out / "attempts.json", all_records)
    summary = []
    for case in cases:
        group = [record for record in all_records if record["query_id"] == case["query_id"]]
        row = dict(query_id=case["query_id"])
        row.update({record["phase"] + "_ms": record["timing_ms"] for record in group})
        hot = [record["timing_ms"] for record in group[1:]
               if record["outcome"] == "executed" and record["temperature_status"].startswith("hot")]
        row.update(hot_median_ms=statistics.median(hot) if len(hot) == 3 else None,
                   hot_min_ms=min(hot) if hot else None, hot_max_ms=max(hot) if hot else None,
                   statuses=";".join(record["outcome"] for record in group),
                   independent_correctness="skipped-user-request")
        summary.append(row)
    with (out / "summary.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    run.write(out / "collection-complete.json", dict(
        finished_utc=run.stamp(), instances=13, attempts=len(all_records),
        outcomes=dict(Counter(record["outcome"] for record in all_records)), profile=PROFILE,
        validation="skipped-user-request", new_sql_replayed=False,
    ))
    run.no_engines()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    # Keep one exclusive owner for the installed server throughout the diagnostic.
    with Path("/var/lib/clickhouse/.olap-diagnostic.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect(args.out.resolve())


if __name__ == "__main__":
    main()
