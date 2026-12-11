#!/usr/bin/env python3
"""Probe CLI framing/settings using toy SQL only, never manifest queries."""
import argparse
import json
from pathlib import Path
import subprocess

import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(exist_ok=False)
    run.no_engines()
    server, server_dir, argv = run.start_server(
        root / "toy", Path("/var/lib/clickhouse") / ("olap-compare-preflight-" + root.parent.name))
    try:
        queries = [
            "SELECT 17 AS toy_integer, '  a,b  ' AS toy_text, CAST(NULL AS Nullable(Int32)) AS toy_null",
            "SELECT missing_probe_column",
            "SELECT 19 AS toy_integer",
        ]
        text = "\n".join(f"/* {run.PREFIX}{i}__ */\n{query};" for i, query in enumerate(queries)) + "\n"
        cmd = [run.CLIENT, "--config-file", str(run.CONFIG), "--port", str(run.PORT),
               "--multiquery", "--echo", "--time", "--ignore-error", *run.clickhouse_options(run.MEMORY, run.THREADS),
               "--format", "TabSeparatedWithNames"]
        result = subprocess.run(cmd, input=text, capture_output=True, text=True)
        (root / "clickhouse.stdout").write_text(result.stdout)
        (root / "clickhouse.stderr").write_text(result.stderr)
        run.write(root / "clickhouse.command.json", dict(argv=cmd, returncode=result.returncode, server_argv=argv))
        if "\n17\t  a,b  \t\\N\n" not in result.stdout or "\n19\n" not in result.stdout:
            raise RuntimeError("Native ClickHouse options/framing did not produce both complete toy answers")
        meta = ("SELECT database,table,sum(rows) AS rows,sum(bytes_on_disk) AS bytes_on_disk,count() AS parts "
                "FROM system.parts WHERE active AND database IN ('ssb_sf10','ssb_sf10_flat') GROUP BY database,table ORDER BY database,table FORMAT JSONEachRow")
        for label, query in [
            ("clickhouse-tables", meta),
            ("clickhouse-columns", "SELECT database,table,name,type FROM system.columns WHERE database IN ('ssb_sf10','ssb_sf10_flat') ORDER BY database,table,position FORMAT JSONEachRow"),
            ("clickhouse-settings", "SELECT name,value FROM system.settings WHERE name IN ('max_threads','max_memory_usage','use_query_cache','compile_expressions','compile_aggregate_expressions','join_algorithm','join_use_nulls','aggregate_functions_null_for_empty','use_uncompressed_cache') ORDER BY name FORMAT JSONEachRow"),
            ("clickhouse-query-log-columns", "SELECT name,type FROM system.columns WHERE database='system' AND table='query_log' AND name IN ('peak_threads_usage','Settings','ProfileEvents','memory_usage','thread_ids') FORMAT JSONEachRow"),
        ]:
            data = subprocess.run(run.ch(query), capture_output=True, check=True)
            (root / (label + ".jsonl")).write_bytes(data.stdout)
        print("CLICKHOUSE STDOUT:\n" + result.stdout)
        print("CLICKHOUSE STDERR:\n" + result.stderr)
    finally:
        run.stop(server, server_dir)
    duck = "\n".join([
        ".bail off", ".timer on", ".mode csv", ".headers on", '.nullvalue "\\\\N"',
        f".print {run.PREFIX}0__",
        "SELECT 17 AS toy_integer, '  a,b  ' AS toy_text, CAST(NULL AS INTEGER) AS toy_null;",
        f".print {run.PREFIX}1__", "SELECT missing_probe_column;",
        f".print {run.PREFIX}2__", "SELECT 19 AS toy_integer;",
        f".print {run.PREFIX}3__", ".quit", "",
    ])
    result = subprocess.run([str(run.DUCK), "-no-init", "-batch", ":memory:"],
                            input=duck, capture_output=True, text=True)
    (root / "duckdb.stdout").write_text(result.stdout)
    (root / "duckdb.stderr").write_text(result.stderr)
    print("DUCKDB STDOUT:\n" + result.stdout)
    print("DUCKDB STDERR:\n" + result.stderr)
    for variant, name in [("star", "ssb_sf10.duckdb"), ("flat", "ssb_sf10_flat.duckdb")]:
        cmd = [str(run.DUCK), "-no-init", "-readonly", "-json", str(run.DATA / name), "-c",
               "SELECT table_name,estimated_size,sql FROM duckdb_tables() WHERE NOT internal ORDER BY table_name"]
        result = subprocess.run(cmd, capture_output=True, check=True)
        (root / ("duckdb-" + variant + "-metadata.json")).write_bytes(result.stdout)
    settings = subprocess.run(
        [str(run.DUCK), "-no-init", "-readonly", "-json",
         "-cmd", f"SET threads={run.THREADS}; SET memory_limit='{run.MEMORY}B';",
         str(run.DATA / "ssb_sf10.duckdb"), "-c",
         "SELECT name,value FROM duckdb_settings() WHERE name IN "
         "('threads','memory_limit','enable_object_cache','enable_external_file_cache','temp_directory') ORDER BY name"],
        check=True, capture_output=True)
    (root / "duckdb-settings.json").write_bytes(settings.stdout)
    run.no_engines()
    print("Preflight complete; no manifest SQL executed.")


if __name__ == "__main__":
    main()
