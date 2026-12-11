#!/usr/bin/env python3
"""Resident-data setup only. Never run or prepare a benchmark result query."""
import json
from pathlib import Path
import shlex
import subprocess


DATABASE = "olap_resident"
COPY_ROWS = 1_000_000


def tables(variant):
    if variant == "flat":
        return ["lineorder_flat"]
    if variant == "star":
        return ["lineorder", "customer", "supplier", "part", "ddate"]
    raise ValueError("Unknown schema variant")


def source_database(variant):
    return "ssb_sf10" if variant == "star" else "ssb_sf10_flat"


def sql_string(value):
    return "'" + str(value).replace("'", "''") + "'"


def shell_line(command):
    # DuckDB quotes individual dot-command arguments; redirection must be inside CMD.
    return ".shell " + json.dumps(command)


def expected(variant, data):
    counts = json.loads((data / "completion.json").read_text())["row_counts"]
    schema = json.loads((data / "schema.json").read_text())
    return {name: dict(rows=counts["lineorder" if name == "lineorder_flat" else name],
                       columns=len(schema["flat_columns"] if name == "lineorder_flat" else schema["tables"][name]))
            for name in tables(variant)}


def swap_snapshot():
    fields = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
    return {key: int(fields[key]) for key in ("pswpin", "pswpout")}


def verify_swap(before, after):
    return before == after


def verify_tables(actual, wanted):
    observed = {row["table_name"]: dict(rows=int(row["rows"]), columns=int(row["columns"])) for row in actual}
    if observed != wanted or len(actual) != len(wanted):
        raise RuntimeError("Resident table metadata differs from the complete source: " + repr(observed))


def clickhouse_setup(variant):
    lines = [f"CREATE DATABASE {DATABASE}"]
    source = source_database(variant)
    for name in tables(variant):
        lines += [
            f"CREATE TABLE {DATABASE}.{name} AS {source}.{name} ENGINE=Memory SETTINGS compress=1",
            f"INSERT INTO {DATABASE}.{name} SELECT * FROM {source}.{name}",
        ]
    return ";\n".join(lines) + ";\n"


def preload_clickhouse(api, variant, directory, memory, threads):
    setup = clickhouse_setup(variant)
    (directory / "preload.sql").write_text(setup)
    argv = [api.CLIENT, "--config-file", str(api.CONFIG), "--port", str(api.PORT),
            "--multiquery", "--time", "--max_threads", str(threads),
            "--max_memory_usage", str(memory), "--use_query_cache=0",
            "--compile_expressions=0", "--compile_aggregate_expressions=0", "--query", setup]
    with (directory / "preload.stdout").open("xb") as stdout, (directory / "preload.stderr").open("xb") as stderr:
        subprocess.run(argv, check=True, stdout=stdout, stderr=stderr, timeout=1800)
    metadata = (
        "SELECT name AS table_name,total_rows AS rows,total_bytes AS bytes,engine,"
        f"(SELECT count() FROM system.columns c WHERE c.database='{DATABASE}' AND c.table=t.name) AS columns,"
        f"create_table_query FROM system.tables t WHERE database='{DATABASE}' ORDER BY name FORMAT JSONEachRow")
    result = subprocess.run(api.ch(metadata), capture_output=True, check=True, text=True)
    (directory / "resident-tables.jsonl").write_text(result.stdout)
    actual = [json.loads(line) for line in result.stdout.splitlines()]
    verify_tables(actual, expected(variant, api.DATA))
    if any(row["engine"] != "Memory" or "compress = 1" not in row["create_table_query"] for row in actual):
        raise RuntimeError("ClickHouse resident tables are not the required compressed Memory profile")
    api.write(directory / "preload.json", dict(
        argv=argv, ready=True, benchmark_sql_preexecuted=False, database=DATABASE,
        representation="Memory compress=1, no row/byte retention cap", tables=actual))
    return actual


def duckdb_input(variant, directory, data, memory, threads, checkpoint_batches=1):
    """Setup runs in the measured client's connection, before its SQL timer."""
    if not isinstance(checkpoint_batches, int) or not 1 <= checkpoint_batches <= 10:
        raise ValueError("Checkpoint cadence must be between 1 and 10 bounded copy batches")
    database = data / (source_database(variant) + ".duckdb")
    lines = [
        ".bail on", ".timer off",
        f"SET threads={threads};",
        f"SET memory_limit='{memory}B';",
        f"SET temp_directory={sql_string(directory / 'tmp')};",
        "SET max_temp_directory_size='0B';",
        f"ATTACH {sql_string(database)} AS source (READ_ONLY);",
        f"ATTACH ':memory:' AS {DATABASE} (COMPRESS);",
        f"COPY FROM DATABASE source TO {DATABASE} (SCHEMA);",
        "PRAGMA force_checkpoint;",
    ]
    wanted = expected(variant, data)
    # Bound transient uncompressed data, including the 58-column flat table.
    # The immutable imported source has native row IDs; final exact row counts
    # reject incomplete copies instead of silently accepting a smaller dataset.
    for name, row in wanted.items():
        for batch, begin in enumerate(range(0, row["rows"], COPY_ROWS), 1):
            end = min(begin + COPY_ROWS, row["rows"])
            lines.append(
                f"INSERT INTO {DATABASE}.{name} SELECT * FROM source.{name} "
                f"WHERE rowid>={begin} AND rowid<{end};")
            if batch % checkpoint_batches == 0 or end == row["rows"]:
                lines.append(f"FORCE CHECKPOINT {DATABASE};")
        lines += [
            "COPY (SELECT column_name,compression,sum(count) AS segment_values FROM "
            f"pragma_storage_info('{DATABASE}.{name}') GROUP BY column_name,compression "
            "ORDER BY column_name,compression) TO " + sql_string(directory / ("compression-" + name + ".json")) +
            " (FORMAT JSON, ARRAY true);",
        ]
    lines += [f"USE {DATABASE};", "DETACH source;"]
    checks = [
        f"(SELECT count(*) FROM duckdb_tables() WHERE database_name='{DATABASE}' AND NOT internal)={len(wanted)}",
        "(SELECT count(*) FROM duckdb_databases() WHERE path IS NOT NULL AND path<>'')=0",
    ]
    for name, row in wanted.items():
        checks.append(
            f"(SELECT estimated_size={row['rows']} AND column_count={row['columns']} FROM duckdb_tables() "
            f"WHERE database_name='{DATABASE}' AND table_name='{name}')")
    lines += [
        "COPY (SELECT CASE WHEN " + " AND ".join(checks) +
        " THEN true ELSE error('Resident database metadata mismatch') END AS ready,"
        "current_setting('threads') AS threads,current_setting('memory_limit') AS memory_limit,"
        "current_setting('max_temp_directory_size') AS max_temp_directory_size) TO " +
        sql_string(directory / "resident-ready.json") + " (FORMAT JSON, ARRAY true);",
        "COPY (SELECT table_name,estimated_size AS rows,column_count AS columns FROM duckdb_tables() "
        f"WHERE database_name='{DATABASE}' AND NOT internal ORDER BY table_name) TO " +
        sql_string(directory / "resident-tables.json") + " (FORMAT JSON, ARRAY true);",
        "COPY (SELECT * FROM duckdb_memory()) TO " + sql_string(directory / "resident-memory.json") +
        " (FORMAT JSON, ARRAY true);",
        shell_line(f"cat /proc/$PPID/status > {shlex.quote(str(directory / 'ready.status'))}"),
        shell_line(f"cat /proc/vmstat > {shlex.quote(str(directory / 'ready.vmstat'))}"),
    ]
    return "\n".join(lines) + "\n"


def duckdb_finish(directory):
    return "\n".join([
        ".timer off",
        shell_line(f"cat /proc/$PPID/status > {shlex.quote(str(directory / 'finished.status'))}"),
        shell_line(f"cat /proc/vmstat > {shlex.quote(str(directory / 'finished.vmstat'))}"),
        ".quit", "",
    ])


def verify_duckdb(directory, variant, data, threads, finished_required=True):
    ready = json.loads((directory / "resident-ready.json").read_text())
    actual = json.loads((directory / "resident-tables.json").read_text())
    if len(ready) != 1 or ready[0]["ready"] is not True or int(ready[0]["threads"]) != threads:
        raise RuntimeError("DuckDB did not confirm resident setup")
    verify_tables(actual, expected(variant, data))
    names = ("ready.status", "finished.status") if finished_required else ("ready.status",)
    for name in names:
        status = (directory / name).read_text()
        fields = {line.split(":", 1)[0]: line.split(":", 1)[1].strip()
                  for line in status.splitlines() if ":" in line}
        if fields.get("Name") != "duckdb":
            raise RuntimeError("DuckDB process snapshot has the wrong identity: " + name)
    return ready[0]
