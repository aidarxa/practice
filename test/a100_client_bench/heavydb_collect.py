#!/usr/bin/env python3
"""Collect the SF20 Star schedule in the HeavyDB 10.0.0 benchmark container."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess
import time

from remote_collect import no_engines, requests, stamp, tail, write


PRODUCT = "/opt/heavyai/bin"
OBSERVER = "client_output_timer_ubuntu22"
PORT = 6274
LIMIT = 1000
CLIENT = (f"{PRODUCT}/heavysql", "--user", "admin", "--server", "127.0.0.1",
          "--timing", "--history", "/dev/null", "--max-display-rows", str(LIMIT))
SERVER = (f"{PRODUCT}/heavydb", "--allow-cpu-retry=false", "--allow-query-step-cpu-retry=false")
NATIVE_TIME = (
    "export LC_ALL=C TZ=UTC TERM=dumb\n"
    "TIMEFORMAT='{\"wall_s\":%6R,\"user_s\":%6U,\"system_s\":%6S}'\n"
    'file=$1\nshift\n{ time "$@" 2>&3; } 3>&2 2>"$file"\n'
)
FALLBACK = re.compile(rb"Retry the query via CPU mode|retrying on CPU|falling back to CPU-only mode|"
                      rb"build isn't CUDA enabled", re.IGNORECASE)


class BenchContainer:
    def __init__(self, root, image, password_file, out):
        self.root, self.image, self.out = root, image, out
        self.name = f"nir-heavydb-{os.getpid()}"
        self.password = password_file.read_text().strip()
        if not self.password:
            raise RuntimeError("Empty instance password")

    def __enter__(self):
        no_engines()
        mounts = [
            f"{self.root}/tools:{self.root}/tools:ro",
            f"{self.root}/heavydb-storage:{self.root}/heavydb-storage",
            f"{self.root}/heavydb-import:{self.root}/heavydb-import:ro",
            f"{self.out}:{self.out}",
        ]
        argv = ["docker", "run", "--detach", "--name", self.name, "--gpus", "all",
                "--network", "none", "--entrypoint", "/bin/sleep"]
        argv += [word for mount in mounts for word in ("--volume", mount)]
        subprocess.run([*argv, self.image, "infinity"], check=True, stdout=subprocess.DEVNULL)
        return self

    def __exit__(self, *_):
        subprocess.run(["docker", "rm", "-f", self.name], check=True, stdout=subprocess.DEVNULL)

    def exec(self, argv, interactive=False):
        return ["docker", "exec", *(("-i",) if interactive else ()), self.name, *map(str, argv)]

    def server(self, directory, storage=None):
        logs = directory / "server-logs"
        logs.mkdir()
        argv = [*SERVER, "--data", str(storage or self.root / "heavydb-storage"),
                "--log-directory", str(logs)]
        write(directory / "server-command.json", argv)
        with (directory / "server.stdout").open("xb") as stdout:
            return subprocess.Popen(self.exec(argv), stdout=stdout, stderr=subprocess.STDOUT)

    def wait_ready(self, process, directory):
        probe = ("import socket; socket.create_connection(('127.0.0.1',"
                 f"{PORT}),2).close()")
        # Startup readiness only; these clocks do not produce a SQL interval.
        deadline = time.monotonic() + 120
        while process.poll() is None and time.monotonic() < deadline:
            result = subprocess.run(self.exec(["python3", "-c", probe]), capture_output=True)
            if result.returncode == 0:
                return
            time.sleep(0.25)
        raise RuntimeError(f"HeavyDB not ready; see {directory / 'server.stdout'}")

    def stop_server(self, process):
        if process.poll() is None:
            # Stop the server inside the container; killing only the docker client is insufficient.
            stop = ("for p in /proc/[0-9]*/comm; do "
                    'if [ "$(cat "$p" 2>/dev/null)" = heavydb ]; then '
                    'id=${p%/comm}; kill -TERM "${id##*/}"; fi; done')
            subprocess.run(self.exec(["bash", "-c", stop]), check=True)
            process.wait(timeout=60)

    def client(self):
        return [*CLIENT, "--passwd", self.password]


def build_import_sql(manifest, directory):
    tables = {}
    for line in manifest.read_text().splitlines():
        fields = line.split("\t")
        if fields[0] == "column":
            _, column, storage_name, kind, _ = fields
            table = storage_name.rstrip("0123456789").lower()
            sql_type = "TEXT" if kind == "FixedText" else "INTEGER"
            tables.setdefault(table, []).append(f"{column} {sql_type} NOT NULL")
    statements = []
    for table, columns in tables.items():
        path = str(directory / f"{table}.tbl")
        statements += [
            f"CREATE TABLE {table} ({', '.join(columns)});",
            f"COPY {table} FROM '{path}' WITH (delimiter='|', header='false', quoted='false', "
            "trim_spaces='false', max_reject=0);",
        ]
    return "\n".join(statements) + "\n"


def prepare_database(container, directory, source, manifest, table_rows):
    directory.mkdir()
    stage = container.root / "heavydb-import"
    target_sql = directory / "import.sql"
    target_sql.write_text(build_import_sql(manifest, stage))
    for raw in source.glob("*.tbl"):
        name = "ddate.tbl" if raw.name == "date.tbl" else raw.name
        with (stage / name).open("xb") as dest:
            # dbgen emits a trailing field separator; remove only that delimiter.
            subprocess.run(["sed", "s/|$//", str(raw)], stdout=dest, check=True)
    init = [f"{PRODUCT}/initheavy", "--skip-geo", str(container.root / "heavydb-storage")]
    with (directory / "init.stdout").open("xb") as log:
        subprocess.run(container.exec(init), stdout=log, stderr=subprocess.STDOUT, check=True)
    server = container.server(directory)
    try:
        container.wait_ready(server, directory)
        with target_sql.open("rb") as sql, (directory / "import.stdout").open("xb") as log:
            subprocess.run(container.exec(container.client(), interactive=True), stdin=sql, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    finally:
        container.stop_server(server)
    entries = re.findall(rb"Loaded: (\d+) recs, Rejected: (\d+) recs", tail(directory / "import.stdout"))
    if Counter(int(count) for count, rejected in entries if rejected == b"0") != Counter(table_rows.values()):
        raise RuntimeError(f"Import did not report all expected loads without rejects: {directory}")


def server_logs(directory):
    return b"\n".join(path.read_bytes() for path in (directory / "server-logs").iterdir()
                      if path.is_file() and not path.is_symlink()) + tail(directory / "server.stdout")


def observer_command(container, directory):
    argv = [str(container.root / "tools" / OBSERVER), "--out", str(directory),
            "--plan", str(directory / "requests.tsv"), "--marker", str(directory / "ready.marker"),
            "--metric", "client_display_ms", "--", *container.client()]
    return container.exec(["bash", "-c", NATIVE_TIME, "native-time", directory / "process.time.json", *argv])


def check_protocol(container, directory):
    directory.mkdir()
    storage = "/tmp/heavydb-observer-probe"
    subprocess.run(container.exec(["mkdir", storage]), check=True)
    with (directory / "init.stdout").open("xb") as log:
        subprocess.run(container.exec([f"{PRODUCT}/initheavy", "--skip-geo", storage]),
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    fixture = directory / "fixture.csv"
    fixture.write_text("".join(f"{n}\n" for n in range(1500)))
    setup = ("CREATE TABLE observer_fixture (n INTEGER NOT NULL);\n"
             f"COPY observer_fixture FROM '{fixture}' WITH (header='false', max_reject=0);\n")
    server = container.server(directory, storage)
    try:
        container.wait_ready(server, directory)
        with (directory / "setup.stdout").open("xb") as log:
            subprocess.run(container.exec(container.client(), interactive=True), input=setup.encode(),
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        requests(directory, [(r"\gpu", 10000), ("SELECT n FROM observer_fixture ORDER BY n;", 30000),
                             ("SELECT n FROM observer_missing;", 10000),
                             ("SELECT n FROM observer_fixture WHERE n=0;", 30000)])
        (directory / "ready.marker").write_bytes(b"heavysql> ")
        with (directory / "observer.stdout").open("xb") as stdout, (directory / "observer.stderr").open("xb") as stderr:
            subprocess.run(observer_command(container, directory), stdout=stdout, stderr=stderr, check=True)
    finally:
        container.stop_server(server)
    preview = tail(directory / "response-1.raw")
    error = tail(directory / "response-2.raw")
    subsequent = tail(directory / "response-3.raw")
    logs = server_logs(directory)
    if (b"1500 rows returned." not in preview or b"Rows shown: 1000" not in preview
            or b"observer_missing" not in error.lower() or b"1 rows returned." not in subsequent
            or b"sets GPU mode." not in logs or FALLBACK.search(logs)):
        raise RuntimeError(f"HeavySQL display/GPU protocol probe failed: {directory}")
    print("HEAVYSQL_GPU_PROTOCOL_COMPLETE", flush=True)


def execution_records(directory, batch):
    events_path = directory / "client-events.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines()] if events_path.exists() else []
    measured = {e["index"]: e for e in events if e["event"] == "request"}
    records, previous_ok = [], True
    for index, item in enumerate(batch["items"], 1):
        event = measured.get(index)
        raw = directory / f"response-{index}.raw"
        data = tail(raw)
        timing = re.search(rb"Execution time: ([0-9.]+) ms, Total time: ([0-9.]+) ms", data)
        returned = re.search(rb"(?m)^\s*(\d+) rows returned\.\r?$", data)
        shown = re.search(rb"(?m)^Rows shown: (\d+)\r?$", data)
        count = int(returned[1]) if returned else 0 if b"No rows returned." in data else None
        outcome = "not-executed"
        if event and event["complete"]:
            if b"Retrying connection" in data:
                outcome = "transport-retry"
            else:
                outcome = "executed" if count is not None and timing else "query-error"
        elif event:
            outcome = "timeout" if "deadline" in event.get("error", "") else "incomplete-output"
        records.append(dict(
            case_id=item["case"]["id"], query_id=item["case"]["query_id"],
            statement_index=item["case"]["statement_index"], phase=item["phase"], position=index,
            temperature_status="repeat-after-error" if item["phase"].startswith("hot") and not previous_ok else item["phase"],
            outcome=outcome, client_display_ms=event.get("client_display_ms") if event else None,
            output_bytes=event.get("output_bytes", 0) if event else 0,
            rows_returned=count, rows_shown=int(shown[1]) if shown else count,
            summary_ms=None, server_execution_ms=float(timing[1]) if timing else None,
            server_total_ms=float(timing[2]) if timing else None,
            response_file=str(raw.relative_to(directory.parent)),
            error=data.decode(errors="replace").strip()[-1000:] if outcome in ("query-error", "transport-retry")
            else event.get("error") if event else None,
            correctness="not-checked"))
        previous_ok = previous_ok and outcome == "executed"
    return records


def collect_batch(container, directory, batch):
    server = container.server(directory)
    try:
        container.wait_ready(server, directory)
        # Reject CPU-only startup, before any benchmark SQL can be sent.
        gpu = subprocess.run(container.exec(container.client(), interactive=True),
                             input=b"\\gpu\n", capture_output=True, timeout=30)
        (directory / "gpu-preflight.stdout").write_bytes(gpu.stdout)
        (directory / "gpu-preflight.stderr").write_bytes(gpu.stderr)
        if gpu.returncode or gpu.stderr or b"sets GPU mode." not in server_logs(directory):
            raise RuntimeError(f"GPU mode was not confirmed: {directory}")
        command = observer_command(container, directory)
        write(directory / "command.json", command[:-1] + ["<redacted>"])
        with (directory / "observer.stdout").open("xb") as stdout, (directory / "observer.stderr").open("xb") as stderr:
            result = subprocess.run(command, stdout=stdout, stderr=stderr)
    finally:
        container.stop_server(server)
    logs = server_logs(directory)
    gpu_ready_requests = logs.count(b"sets GPU mode.")
    if gpu_ready_requests < 2 or FALLBACK.search(logs):
        raise RuntimeError(f"GPU-only execution not confirmed: {directory}")
    records = execution_records(directory, batch)
    if any(r["rows_shown"] is not None and r["rows_shown"] > LIMIT for r in records):
        raise RuntimeError(f"Client output exceeded the configured window: {directory}")
    write(directory / "process.json", dict(returncode=result.returncode, finished_utc=stamp(),
                                           gpu_mode_confirmations=gpu_ready_requests))
    write(directory / "records.json", records)
    print(batch["tag"], dict(Counter(r["outcome"] for r in records)), flush=True)
    for record in records:
        if record["outcome"] != "executed":
            print("ATTEMPT_FAILURE", json.dumps(record, ensure_ascii=False), flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "frozen-series", "tables", "password-file", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    frozen = json.loads(args.frozen_series.read_text())
    if frozen["scale"] != 20 or len(frozen["batches"]) != 67 or frozen["planned_attempts"] != 330:
        raise RuntimeError("Unexpected frozen query schedule")
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "series.json", dict(
        engine="HeavyDB", version="10.0.0", variant="star", scale=20, image=args.image,
        profile="client-display-window-v1", metric="client_display_ms", output_row_limit=LIMIT,
        display_selection="last 1000 rows of the complete result received by the Thrift client",
        planned_attempts=330, planned_instances=67, cases=frozen["cases"],
        table_rows=frozen["table_rows"], gpu_retry=False, query_step_cpu_retry=False))
    for name in ("heavydb-storage", "heavydb-import"):
        (args.root / name).mkdir()
    manifest = args.root / "data/sf20/dataset.manifest"
    records = []
    with BenchContainer(args.root, args.image, args.password_file, args.out) as container:
        check_protocol(container, args.out / "protocol")
        prepare_database(container, args.out / "import", args.tables, manifest, frozen["table_rows"])
        for batch in frozen["batches"]:
            directory = args.out / batch["tag"]
            directory.mkdir()
            commands = [(r"\gpu", 10000)]
            commands += [(i["case"]["sql"].rstrip(";") + ";", i["case"]["timeout_sec"] * 1000)
                         for i in batch["items"]]
            requests(directory, commands)
            (directory / "ready.marker").write_bytes(b"heavysql> ")
            records.extend(collect_batch(container, directory, batch))
    write(args.out / "attempts.json", records)
    write(args.out / "collection-complete.json", dict(
        finished_utc=stamp(), planned_attempts=330, records=len(records),
        outcomes=dict(Counter(r["outcome"] for r in records))))


if __name__ == "__main__":
    main()
