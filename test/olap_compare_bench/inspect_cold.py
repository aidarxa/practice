#!/usr/bin/env python3
"""Read historical query-log counters only; never execute the measured SSB SQL."""
import argparse
import json
from pathlib import Path
import subprocess

import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    target = out / "analysis/cold-counter-read"
    target.mkdir(exist_ok=False)
    records = [json.loads(line) for line in (out / "analysis/attempts.jsonl").read_text().splitlines()]
    wanted = {r["server_event"]["query_id"]: {
        "id": r["id"], "phase": r["phase"], "native_ms": r["timing_ms"], "process": r["process"]
    } for r in records if r["engine"] == "clickhouse" and r["variant"] == "star" and
              r["query_id"] in ("q11", "q12", "q21", "q22") and r["outcome"] == "executed"}
    run.no_engines()
    server, server_dir, argv = run.start_server(
        target / "metadata-reader", Path("/var/lib/clickhouse/olap-compare-cold-counter-read"))
    try:
        literals = ",".join("'" + value.replace("'", "''") + "'" for value in wanted)
        query = ("SELECT query_id,query_duration_ms,read_rows,read_bytes,memory_usage,peak_threads_usage,ProfileEvents "
                 "FROM system.query_log WHERE type='QueryFinish' AND is_initial_query=1 AND query_id IN (" +
                 literals + ") FORMAT JSONEachRow")
        command = run.ch(query)
        result = subprocess.run(command, capture_output=True, check=True, text=True)
        (target / "query-log.jsonl").write_text(result.stdout)
        (target / "stderr.txt").write_text(result.stderr)
        run.write(target / "command.json", dict(
            argv=command, server_argv=argv, started_queries_are="Historical system.query_log read only",
            benchmark_sql_executed=False))
    finally:
        run.stop(server, server_dir)
    observed = {}
    for line in result.stdout.splitlines():
        event = json.loads(line)
        observed[event["query_id"]] = dict(**wanted[event["query_id"]], **event)
    run.write(target / "profiles.json", dict(
        records=list(observed.values()), requested=len(wanted), recovered=len(observed),
        missing=[key for key in wanted if key not in observed], new_measurements=False))
    keys = ("OSReadBytes", "ReadBufferFromFileDescriptorReadBytes", "ReadCompressedBytes",
            "DiskReadElapsedMicroseconds", "FileOpen", "MarkCacheHits", "MarkCacheMisses",
            "CompileExpressionsMicroseconds", "CompileFunction", "CompiledFunctionExecute")
    for record in sorted(observed.values(), key=lambda r: (r["id"], r["process"], r["phase"])):
        print(json.dumps({key: record[key] for key in ("id", "phase", "native_ms", "read_rows", "read_bytes")} |
                         {"counters": {key: record["ProfileEvents"].get(key) for key in keys}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
