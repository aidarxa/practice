#!/usr/bin/env python3
"""Time preload alone, with no benchmark SQL and no result verification."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import resident
import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint-batches", type=int, nargs="+", default=[5, 10])
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(exist_ok=False)
    results = []
    for cadence in args.checkpoint_batches:
        run.no_engines()
        directory = root / ("every-" + str(cadence))
        directory.mkdir()
        (directory / "tmp").mkdir()
        text = resident.duckdb_input("flat", directory, run.DATA, run.MEMORY, run.THREADS, cadence)
        text += resident.duckdb_finish(directory)
        (directory / "stdin.sql").write_text(text)
        argv = [str(run.DUCK), "-no-init", "-batch", ":memory:"]
        timed = [
            "bash", "-c",
            'TIMEFORMAT=\'{"wall_s":%6R,"user_s":%6U,"system_s":%6S}\'; '
            'timer=$1; shift; { time "$@"; } 2>"$timer"',
            "native-preload", str(directory / "process.time"),
            "bash", "-c", 'errors=$1; shift; exec "$@" 2>"$errors"',
            "client-stderr", str(directory / "stderr.log"), *argv,
        ]
        before = resident.swap_snapshot()
        with (directory / "stdin.sql").open("rb") as stdin, (directory / "stdout.log").open("xb") as stdout:
            result = subprocess.run(timed, stdin=stdin, stdout=stdout, stderr=subprocess.PIPE, timeout=600,
                                    env=dict(os.environ, LC_ALL="C", TZ="UTC"))
        (directory / "launcher.stderr").write_bytes(result.stderr)
        run.no_engines()
        record = dict(checkpoint_batches=cadence, copy_rows=resident.COPY_ROWS,
                      checkpoints=text.count("FORCE CHECKPOINT"), inserts=text.count("INSERT INTO"),
                      returncode=result.returncode, argv=argv, timed_argv=timed,
                      native_time=json.loads((directory / "process.time").read_text()),
                      swap_before=before, swap_after=resident.swap_snapshot(),
                      benchmark_sql_executed=False, result_validation_executed=False)
        if result.returncode == 0:
            resident.verify_duckdb(directory, "flat", run.DATA, run.THREADS)
            memory = json.loads((directory / "resident-memory.json").read_text())
            record["memory_tracker_bytes"] = sum(row["memory_usage_bytes"] for row in memory)
            status = (directory / "ready.status").read_text()
            record["process_memory"] = {
                line.split(":", 1)[0]: line.split(":", 1)[1].strip()
                for line in status.splitlines() if line.startswith(("VmHWM:", "VmRSS:", "VmSwap:"))}
        run.write(directory / "result.json", record)
        results.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        if result.returncode:
            raise RuntimeError("Preload candidate failed; no benchmark SQL was executed")
    run.write(root / "results.json", results)


if __name__ == "__main__":
    main()
