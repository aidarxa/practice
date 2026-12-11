#!/usr/bin/env python3
"""Verify exact memory/thread CLI setup without executing any manifest SQL."""
import csv
import json
from pathlib import Path
import subprocess

import run


def main():
    root = run.ROOT.parent / "preflight/applied-settings"
    root.mkdir(exist_ok=False)
    run.no_engines()
    server, server_dir, _ = run.start_server(
        root / "toy", Path("/var/lib/clickhouse") / ("olap-settings-" + run.ROOT.parent.name))
    try:
        query = ("SELECT getSetting('max_threads') AS threads,getSetting('max_memory_usage') AS memory_bytes,"
                 "getSetting('use_query_cache') AS use_query_cache FORMAT JSONEachRow")
        command = run.ch(query) + ["--max_threads", str(run.THREADS),
                                  "--max_memory_usage", str(run.MEMORY), "--use_query_cache=0"]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        actual = json.loads(result.stdout)
        assert int(actual["threads"]) == run.THREADS
        assert int(actual["memory_bytes"]) == run.MEMORY
        assert int(actual["use_query_cache"]) == 0
        run.write(root / "clickhouse.json", actual)
        print("ClickHouse applied:", actual)
    finally:
        run.stop(server, server_dir)
    temp = root / "tmp"
    temp.mkdir()
    setup = (
        f"SET threads={run.THREADS}; SET memory_limit='{run.MEMORY}B'; SET temp_directory='{temp}'; "
        "COPY (SELECT current_setting('threads') AS threads,current_setting('memory_limit') AS memory_limit) "
        f"TO '{root / 'duckdb.csv'}' (FORMAT CSV,HEADER);"
    )
    command = [str(run.DUCK), "-no-init", "-readonly", "-batch", "-cmd", setup,
               str(run.DATA / "ssb_sf10.duckdb")]
    result = subprocess.run(command, input=".timer on\n.mode csv\nSELECT 170019 AS configuration_probe;\n.quit\n",
                            check=True, capture_output=True, text=True)
    (root / "duckdb.stdout").write_text(result.stdout)
    (root / "duckdb.stderr").write_text(result.stderr)
    with (root / "duckdb.csv").open(newline="") as stream:
        actual = list(csv.DictReader(stream))[0]
    assert int(actual["threads"]) == run.THREADS
    assert actual["memory_limit"] == "18.6 GiB"
    print("DuckDB applied:", actual, "(requested exactly 20000000000 bytes; native display is rounded)")
    run.no_engines()


if __name__ == "__main__":
    main()
