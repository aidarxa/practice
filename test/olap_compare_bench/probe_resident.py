#!/usr/bin/env python3
"""Verify full SF10 residency without executing any manifest result SQL."""
import argparse
import json
from pathlib import Path
import subprocess

import resident
import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(exist_ok=False)
    for engine in ("clickhouse", "duckdb"):
        for variant in ("star", "flat"):
            run.no_engines()
            directory = root / (engine + "-" + variant)
            directory.mkdir()
            before = resident.swap_snapshot()
            if engine == "clickhouse":
                server, server_dir, argv = run.start_server(
                    directory, Path("/var/lib/clickhouse/olap-compare-resident-preflight"))
                loaded = False
                try:
                    resident.preload_clickhouse(run, variant, directory, run.MEMORY, run.THREADS)
                    loaded = True
                    # Delete only the now-authorized previous comparative query log records.
                    cleanup = "ALTER TABLE system.query_log DELETE WHERE startsWith(log_comment,'olap-compare-') SETTINGS mutations_sync=2"
                    result = subprocess.run(run.ch(cleanup), capture_output=True, check=True)
                    (directory / "old-query-log-cleanup.stderr").write_bytes(result.stderr)
                finally:
                    if loaded:
                        subprocess.run(run.ch(f"DROP DATABASE {resident.DATABASE} SYNC"), check=True)
                    run.stop(server, server_dir)
            else:
                (directory / "tmp").mkdir()
                text = resident.duckdb_input(variant, directory, run.DATA, run.MEMORY, run.THREADS)
                text += resident.duckdb_finish(directory)
                (directory / "stdin.sql").write_text(text)
                argv = [str(run.DUCK), "-no-init", "-batch", ":memory:"]
                with (directory / "stdout.log").open("xb") as stdout, (directory / "stderr.log").open("xb") as stderr:
                    subprocess.run(argv, input=text.encode(), check=True, stdout=stdout, stderr=stderr, timeout=1800)
                resident.verify_duckdb(directory, variant, run.DATA, run.THREADS)
            run.no_engines()
            after = resident.swap_snapshot()
            swap_quiet = resident.verify_swap(before, after)
            run.write(directory / "result.json", dict(
                engine=engine, variant=variant, ready=True, benchmark_sql_executed=False,
                swap_before=before, swap_after=after, swap_observed=not swap_quiet, argv=argv))
            print(engine + "/" + variant + ": complete data loaded; swap_quiet=" +
                  str(swap_quiet) + "; no manifest SQL executed", flush=True)
    result = dict(configurations=4, ready=True, benchmark_sql_executed=False, directory=str(root))
    run.write(root / "complete.json", result)
    run.write(root.parent / "resident-ready.json", result)


if __name__ == "__main__":
    main()
