#!/usr/bin/env python3
"""Collect sequential native CLI timings. No Python query performance timer."""
import argparse
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import shlex
import socket
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import workload
import resident
import continuation

ROOT = workload.ROOT
DATA = Path("/home/aidar/ssb/sf10")
DUCK = Path("/home/aidar/.duckdb/cli/1.5.3/duckdb")
CLIENT = "/usr/bin/clickhouse-client"
SERVER = "/usr/bin/clickhouse-server"
CONFIG = DATA / "clickhouse-client.xml"
MEMORY = 20_000_000_000
THREADS = 12
PORT = 19000
PREFIX = "__OLAP_COMPARE_BOUNDARY_"


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    temporary = path.with_name(path.name + ".writing")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ch(query, port=PORT):
    return [CLIENT, "--config-file", str(CONFIG), "--host", "127.0.0.1",
            "--port", str(port), "--query", query]


def clickhouse_options(memory, threads):
    return ["--use_query_cache=0", "--max_threads", str(threads),
            "--max_memory_usage", str(memory),
            "--max_bytes_before_external_group_by=0", "--max_bytes_before_external_sort=0",
            "--max_bytes_ratio_before_external_group_by=0", "--max_bytes_ratio_before_external_sort=0"]


def no_engines():
    found = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            name = (proc / "comm").read_text().strip()
            state = (proc / "stat").read_text().rsplit(")", 1)[1].split()[0]
            if state in ("Z", "X"):
                continue
            if name in ("duckdb", "clickhouse-serv", "clickhouse-server", "heavydb", "db_cli"):
                found.append((proc.name, name))
        except (OSError, PermissionError):
            pass
    if found:
        raise RuntimeError("Other database engine processes are active: " + repr(found))


def configure_server(path, server_dir, memory_bytes=MEMORY):
    server_dir.mkdir(parents=True, exist_ok=True)
    shutil.chown(server_dir, user="clickhouse", group="clickhouse")
    tree = ET.parse("/etc/clickhouse-server/config.xml")
    root = tree.getroot()

    def set_value(key, value):
        node = root
        for component in key.split("/"):
            child = node.find(component)
            if child is None:
                child = ET.SubElement(node, component)
            node = child
        node.text = str(value)
    for key, value in {
        "path": "/var/lib/clickhouse/", "tmp_path": "/var/lib/clickhouse/tmp/",
        "user_files_path": "/var/lib/clickhouse/user_files/",
        "format_schema_path": "/var/lib/clickhouse/format_schemas/",
        "users_config": "/etc/clickhouse-server/users.xml",
        "user_directories/users_xml/path": "/etc/clickhouse-server/users.xml",
        "user_directories/local_directory/path": "/var/lib/clickhouse/access/",
        "http_port": 18123, "tcp_port": PORT, "interserver_http_port": 19009,
        "logger/log": server_dir / "server.log", "logger/errorlog": server_dir / "server.err",
        "logger/level": "warning", "logger/console": "false",
        "max_server_memory_usage": memory_bytes + 3_000_000_000, "mark_cache_size": 1024**3,
        "uncompressed_cache_size": 1024**3,
    }.items():
        set_value(key, value)
    tree.write(path, encoding="utf-8", xml_declaration=True)
    os.chmod(path, 0o644)


def start_server(directory, server_root, memory_bytes=MEMORY):
    # Config/logs must be traversable by the existing clickhouse service account.
    server_dir = server_root / directory.name
    configure_server(server_dir / "config.xml", server_dir, memory_bytes)
    argv = ["runuser", "-u", "clickhouse", "--", SERVER,
            "--config-file", str(server_dir / "config.xml")]
    launcher = (server_dir / "launcher.log").open("wb")
    proc = subprocess.Popen(argv, cwd="/var/lib/clickhouse", stdout=launcher,
                            stderr=launcher, start_new_session=True)
    launcher.close()
    # Readiness only; this clock never supplies a query latency.
    deadline = time.monotonic() + 120
    while True:
        if proc.poll() is not None:
            raise RuntimeError("Test server exited during startup: " + str(server_dir))
        try:
            with socket.create_connection(("127.0.0.1", PORT), timeout=0.25):
                break
        except OSError:
            if time.monotonic() >= deadline:
                stop(proc, server_dir)
                raise RuntimeError("ClickHouse startup timeout")
            time.sleep(0.1)
    return proc, server_dir, argv


def owned_servers(server_directory):
    marker = str(server_directory / "config.xml").encode()
    found = []
    for path in Path("/proc").glob("[0-9]*"):
        try:
            name = (path / "comm").read_text().strip()
            state = (path / "stat").read_text().rsplit(")", 1)[1].split()[0]
            if name in ("clickhouse-serv", "clickhouse-server", "ClickHouseWatch") and state not in ("Z", "X"):
                if marker in (path / "cmdline").read_bytes().split(b"\0"):
                    found.append(int(path.name))
                elif b"--config-file=" + marker in (path / "cmdline").read_bytes().split(b"\0"):
                    found.append(int(path.name))
        except (OSError, PermissionError, ProcessLookupError):
            pass
    return found


def stop(proc, server_directory=None):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=30)
    if server_directory is not None:
        # runuser exiting does not prove that the server has finished teardown.
        deadline = time.monotonic() + 60
        while pids := owned_servers(server_directory):
            if time.monotonic() >= deadline:
                for pid in pids:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                for _ in range(300):
                    if not owned_servers(server_directory):
                        break
                    time.sleep(0.1)
                else:
                    raise RuntimeError("Owned server did not finish teardown; next instance not started")
                break
            time.sleep(0.1)


def archive_stdout(directory):
    """Lossless compression only while no database engine is alive."""
    no_engines()
    source = directory / "stdout.log"
    target = directory / "stdout.log.gz"
    partial = directory / "stdout.log.gz.partial"
    if target.exists() or partial.exists():
        raise RuntimeError("Refusing to overwrite an existing transcript archive")
    before = source.stat().st_size
    expected = hashlib.sha256()
    with source.open("rb") as reader, partial.open("xb") as file:
        with gzip.GzipFile(filename="", mode="wb", fileobj=file, compresslevel=1, mtime=0) as writer:
            while block := reader.read(8 * 1024**2):
                expected.update(block)
                writer.write(block)
        file.flush()
        os.fsync(file.fileno())
    actual = hashlib.sha256()
    with gzip.open(partial, "rb") as reader:
        while block := reader.read(8 * 1024**2):
            actual.update(block)
    if expected.digest() != actual.digest():
        raise RuntimeError("Transcript archive did not round-trip; raw stdout preserved")
    partial.replace(target)
    source.unlink()
    return dict(raw_bytes=before, archive_bytes=target.stat().st_size,
                uncompressed_sha256=expected.hexdigest(), format="gzip -1, one CPU thread",
                timing="After client and server exit; before the next database instance starts.")


def query_input(items, engine, quit=True, directory=None):
    lines = []
    if engine == "duckdb":
        lines += [".bail off", ".timer on", ".mode csv", ".headers on", '.nullvalue "\\\\N"']
    for index, item in enumerate(items):
        if engine == "duckdb":
            if directory is not None:
                token = directory / ("watchdog-" + str(index))
                guard = Path(__file__).with_name("watchdog.sh")
                lines.append(resident.shell_line(
                    f"bash {shlex.quote(str(guard))} arm {item['case']['timeout_sec']} "
                    f"$PPID {shlex.quote(str(token))}"))
            lines.append(f".print {PREFIX}{index}__")
            lines.append(item["sql"].rstrip(";") + ";\n")
            if directory is not None:
                lines.append(resident.shell_line(
                    f"bash {shlex.quote(str(guard))} disarm {shlex.quote(str(token))}"))
        else:
            # --echo provides result boundaries without executing marker SELECTs.
            lines.append(f"/* {PREFIX}{index}__ */\n" + item["sql"].rstrip(";") +
                         f"\nSETTINGS max_execution_time={item['case']['timeout_sec']};\n")
    if engine == "duckdb":
        lines += [f".print {PREFIX}{len(items)}__"]
        if quit:
            lines.append(".quit")
    return "\n".join(lines) + "\n"


def client_input(items, engine, variant, directory, memory, threads, checkpoint_batches=1):
    if engine == "clickhouse":
        return query_input(items, engine)
    return (resident.duckdb_input(variant, directory, DATA, memory, threads, checkpoint_batches) +
            query_input(items, engine, quit=False, directory=directory) + resident.duckdb_finish(directory))


def compact_instance(out, info):
    """Extract native records and one answer only after every engine exits."""
    import analyze
    no_engines()
    directory = out / info["directory"]
    if (directory / "records.json").exists():
        raise RuntimeError("Refusing to overwrite compact instance evidence")
    (out / "spool").mkdir(exist_ok=True)
    records = analyze.extract(out, info, False, 0)
    # Verify saved answers before deleting any raw repeated result bytes.
    verified = []
    for metadata_path in (out / "answers" / info["engine"] / info["variant"]).glob("*.gz.json"):
        metadata = json.loads(metadata_path.read_text())
        if metadata["source_process"] != info["directory"]:
            continue
        answer = metadata_path.with_suffix("")
        checksum = hashlib.sha256()
        with gzip.open(answer, "rb") as stream:
            while block := stream.read(8 * 1024**2):
                checksum.update(block)
        if checksum.hexdigest() != metadata["sha256"]:
            raise RuntimeError("Saved full answer failed round-trip; raw stdout preserved")
        verified.append(str(answer.relative_to(out)))
    raw = directory / "stdout.log"
    checksum = digest(raw)
    size = raw.stat().st_size
    write(directory / "records.json", records)
    native = "\n".join(record.get("native_timer_text", "") for record in records)
    (directory / "native-timers.log").write_text(native + "\n")
    write(directory / "stdout-compaction.json", dict(
        raw_bytes=size, raw_sha256=checksum, answers_verified=verified,
        records=len(records), removed_duplicate_payloads=True,
        timing="After client and server exit, before the next database instance; no result checker during SQL."))
    raw.unlink()
    return dict(raw_bytes=size, raw_sha256=checksum, answers_verified=len(verified),
                retained="records.json, native-timers.log, stderr.log, one verified full answer per form")


def prepare(out, memory_bytes=MEMORY, threads=THREADS):
    available = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                         if line.startswith("MemTotal:"))) * 1024
    if threads < 1 or threads > (os.cpu_count() or 1):
        raise ValueError("Requested threads must fit the visible logical CPU count")
    if memory_bytes <= 0 or memory_bytes + 2 * 1024**3 > available:
        raise ValueError("WSL must expose the requested memory plus at least 2 GiB for OS/caches")
    out.mkdir(parents=True, exist_ok=False)
    inventory = out / "inventory"
    inventory.mkdir()
    schema = json.loads((DATA / "schema.json").read_text())["tables"]
    expected_rows = json.loads((DATA / "completion.json").read_text())["row_counts"]
    preflight = out.parent / "preflight"
    resident_check = json.loads((out.parent / "resident-ready.json").read_text())
    if not resident_check["ready"]:
        raise RuntimeError("All four resident profiles must pass capacity checks before collection")
    shutil.copytree(Path(resident_check["directory"]), inventory / "resident-preflight")
    parts = [json.loads(line) for line in (preflight / "clickhouse-tables.jsonl").read_text().splitlines()]
    for row in parts:
        expected = expected_rows["lineorder" if row["table"] == "lineorder_flat" else row["table"]]
        if int(row["rows"]) != expected:
            raise RuntimeError("ClickHouse metadata count differs: " + repr(row))
    for variant in ("star", "flat"):
        tables = json.loads((preflight / ("duckdb-" + variant + "-metadata.json")).read_text())
        for table in tables:
            expected = expected_rows["lineorder" if table["table_name"] == "lineorder_flat" else table["table_name"]]
            if table["estimated_size"] != expected:
                raise RuntimeError("DuckDB stored row statistics differ: " + repr(table))
    shutil.copytree(preflight, inventory / "preflight")
    selected = workload.cases()
    configs = []
    for engine in ("clickhouse", "duckdb"):
        for variant in ("star", "flat"):
            cases = [dict(case, sql_original=case["sql"]) for case in selected
                     if variant == "star" or case["query_id"] not in workload.EXCLUDED]
            assert len(cases) == (66 if variant == "star" else 60)
            for case in cases:
                case["result_types"] = workload.result_types(case, schema)
                case["sql"], case["changes"] = workload.effective(case, engine, variant, schema)
                target = out / "sql" / engine / variant / (case["id"] + ".sql")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(case["sql"] + ";\n")
            configs.append(dict(engine=engine, variant=variant, cases=cases,
                                instances=len(cases) + 1, attempts=len(cases) * 5))
    protected = [DATA / name for name in ("native/dataset.manifest", "ssb_sf10.duckdb", "ssb_sf10_flat.duckdb")]
    protected += [ROOT / "olap_bench/manifest.json", ROOT / "olap_bench/METHODOLOGY.md", DUCK, Path("/usr/bin/clickhouse")]
    protected += list((DATA / "native").glob("*"))
    tables = Path((DATA / "tables-path.txt").read_text().strip())
    protected += list(tables.glob("*.tbl"))
    for line in (DATA / "logs/source-tables.sha256").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if digest(Path(name)) != expected:
            raise RuntimeError("Original generated .tbl changed: " + name)
    scripts = (list(Path(__file__).parent.glob("*.py")) + list(Path(__file__).parent.glob("*.sh")) +
               list(Path(__file__).parent.glob("*.cpp")))
    for script in scripts:
        shutil.copyfile(script, inventory / script.name)
    protected += [Path(__file__).with_name(name) for name in
                  ("run.py", "resident.py", "workload.py", "watchdog.sh", "continuation.py")]
    for config in configs:
        protected += [ROOT / "olap_bench" / c["path"] for c in config["cases"]]
    commands = {"cpu": ["lscpu"], "kernel": ["uname", "-a"], "memory": ["free", "-b"],
                "clickhouse-client": [CLIENT, "--version"], "clickhouse-server": [SERVER, "--version"],
                "duckdb": [str(DUCK), "--version"], "disk": ["df", "-h", str(out)]}
    for label, argv in commands.items():
        result = subprocess.run(argv, capture_output=True, check=True)
        (inventory / (label + ".stdout")).write_bytes(result.stdout)
        (inventory / (label + ".stderr")).write_bytes(result.stderr)
    for name in ("manifest.json", "METHODOLOGY.md"):
        shutil.copyfile(ROOT / "olap_bench" / name, inventory / name)
    shutil.copyfile(DATA / "schema.json", inventory / "schema.json")
    shutil.copyfile(DATA / "logs/source-tables.sha256", inventory / "generation-source-tables.sha256")
    write(out / "series.json", dict(
        prepared_utc=stamp(), configs=configs, attempts=1260, instances=256,
        threads=threads, memory_bytes=memory_bytes, wsl_memory_bytes=available, data=str(DATA),
        sql_preexecuted=False, float_rel_tol=1e-11, float_abs_tol=1e-7,
        excluded_flat=workload.EXCLUDED, protected_sha256={str(p): digest(p) for p in sorted(set(protected))},
        timing="Native CLI timers only; Bash time for complete clients, never a Python query timer.",
        duckdb_timer="1.5.3 accepts .timer on only, not a precision argument; native printed precision retained.",
        watchdog="ClickHouse max_execution_time per SQL; DuckDB native shell deadline sends SIGINT per SQL (120/300 s), guards outside SQL timers; whole-client cap also includes 1800 s preload.",
        caches="Fresh engine process; complete dataset copied into compressed RAM tables before SQL; no prepared benchmark query; source detached for DuckDB; result cache off; DuckDB spill off, ClickHouse settings recorded.",
        resident_profiles={"clickhouse": "Memory compress=1, all tables/columns, no retention limits",
                           "duckdb": "in-memory COMPRESS; COPY SCHEMA; bounded rowid copies + FORCE CHECKPOINT; DETACH source; max_temp_directory_size=0B"},
        stdout="Ordinary uncompressed files during SQL; after both engines exit retain one verified full answer and native records, delete duplicate payloads before next instance. No live result analysis."))
    print("Frozen 1260 attempts /256 instances; no manifest SQL executed.", flush=True)


def previous_instance(directory, expected_index, engine, variant, tag, items, expected_input=None):
    path = directory / "process.json"
    if not path.is_file():
        raise RuntimeError("A started instance has no final metadata; refusing to re-execute its SQL")
    info = json.loads(path.read_text())
    if (info["index"], info["engine"], info["variant"], info["tag"]) != (expected_index, engine, variant, tag):
        raise RuntimeError("Instance identity differs from the frozen schedule")
    if "returncode" not in info or "finished_utc" not in info:
        raise RuntimeError("Instance completion is unknown; refusing replay")
    if expected_input is None:
        expected_input = query_input([dict(item, sql=item["case"]["sql"]) for item in items], engine)
    if (directory / "stdin.sql").read_text() != expected_input:
        raise RuntimeError("Existing SQL differs from the frozen schedule")
    return info


def collect(out, resume=False, continuation_path=None):
    run = json.loads((out / "series.json").read_text())
    if (out / "collection-complete.json").exists():
        raise RuntimeError("This collection is already complete; refusing another pass")
    if (out / "actions.jsonl").exists() and not resume:
        raise RuntimeError("Refusing to restart or replace any measured attempt")
    lock_file = (out.parent / ".engine-benchmark.lock").open("a")
    fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    no_engines()
    policy, protected = continuation.load(out, run, Path(__file__).parent, continuation_path)
    for path, expected in protected.items():
        if digest(path) != expected:
            raise RuntimeError("Input changed before collection: " + path)
    server_root = Path("/var/lib/clickhouse") / ("olap-compare-" + out.name)
    server_root.mkdir(exist_ok=resume)
    shutil.chown(server_root, user="clickhouse", group="clickhouse")
    previous = []
    if resume:
        previous = [json.loads(line) for line in (out / "actions.jsonl").read_text().splitlines()]
        if [row["index"] for row in previous] != list(range(len(previous))):
            raise RuntimeError("Existing ledger is not an uninterrupted prefix")
        audit = out / ("resume-" + stamp().replace(":", "-"))
        audit.mkdir()
        shutil.copyfile(out / "actions.jsonl", audit / "actions-before.jsonl")
        for script in Path(__file__).parent.glob("*.py"):
            shutil.copyfile(script, audit / script.name)
        shutil.copytree(out.parent / "preflight", audit / "preflight")
        write(audit / "resume.json", dict(
            completed_ledger_instances=len(previous), sql_replay=False,
            reason="User-directed preload cadence amendment; preserve completed instances and continue never-started SQL."
                   if policy else "Recover compaction and continue never-started instances.",
            preload_amendment=policy))
    actions = (out / "actions.jsonl").open("a" if resume else "x", buffering=1)
    total_index = 0
    for config in run["configs"]:
        engine, variant = config["engine"], config["variant"]
        group = out / engine / variant
        group.mkdir(parents=True, exist_ok=resume)
        for tag, items in workload.schedule(config["cases"]):
            host = Path("/mnt/c")
            host_low = host.is_dir() and shutil.disk_usage(host).free < 25 * 1024**3
            if shutil.disk_usage(out).free < 25 * 1024**3 or host_low or (out / "STOP").exists():
                raise RuntimeError("Stop request or less than 25 GiB free in WSL/Windows; preserving the partial series")
            no_engines()
            directory = group / tag
            checkpoint_batches = continuation.cadence(policy, total_index, engine, variant)
            if resume and directory.exists():
                expected_input = client_input(
                    [dict(item, sql=item["case"]["sql"]) for item in items], engine, variant,
                    directory, run["memory_bytes"], run["threads"], checkpoint_batches)
                info = previous_instance(directory, total_index, engine, variant, tag, items, expected_input)
                if total_index < len(previous):
                    expected = previous[total_index]
                    if (expected["engine"], expected["variant"], expected["tag"]) != (engine, variant, tag):
                        raise RuntimeError("Ledger differs from frozen schedule")
                    if not (directory / "records.json").exists() or "stdout_compaction" not in info:
                        raise RuntimeError("Completed instance lost its compact native evidence")
                else:
                    if total_index != len(previous):
                        raise RuntimeError("Refusing a non-prefix resumed instance")
                    if (directory / "stdout.log").exists():
                        info["stdout_compaction"] = compact_instance(out, info)
                        write(directory / "process.json", info)
                    if not (directory / "records.json").exists() or "stdout_compaction" not in info:
                        raise RuntimeError("Cannot recover completed instance compaction")
                    event = {k: info.get(k) for k in ("index", "engine", "variant", "tag", "returncode", "timed_out", "started_utc", "finished_utc")}
                    actions.write(json.dumps(event) + "\n")
                    actions.flush()
                    previous.append(event)
                    print(f"Recovered instance {total_index+1} packing only; zero SQL replayed.", flush=True)
                total_index += 1
                continue
            if resume and total_index < len(previous):
                raise RuntimeError("An existing ledger instance directory is missing")
            directory.mkdir()
            for item in items:
                item["sql"] = item["case"]["sql"]
            (directory / "stdin.sql").write_text(client_input(
                items, engine, variant, directory, run["memory_bytes"], run["threads"], checkpoint_batches))
            swap_before = resident.swap_snapshot()
            server = None
            server_dir = None
            info = dict(index=total_index, engine=engine, variant=variant, tag=tag, items=items,
                        directory=str(directory.relative_to(out)), started_utc=stamp(),
                        preload_profile=continuation.profile(engine, checkpoint_batches),
                        checkpoint_batches=checkpoint_batches)
            try:
                if engine == "clickhouse":
                    server, server_dir, server_argv = start_server(directory, server_root / variant, run["memory_bytes"])
                    resident.preload_clickhouse(sys.modules[__name__], variant, directory, run["memory_bytes"], run["threads"])
                    database = resident.DATABASE
                    argv = [CLIENT, "--config-file", str(CONFIG), "--host", "127.0.0.1", "--port", str(PORT),
                            "--database", database, "--multiquery", "--ignore-error", "--echo", "--time",
                            *clickhouse_options(run["memory_bytes"], run["threads"]), "--format", "TabSeparatedWithNames",
                            "--log_queries=1", "--log_query_settings=1", "--log_comment", f"olap-compare-{out.name}-{variant}-{tag}"]
                    info.update(server_launcher_pid=server.pid, server_argv=server_argv, server_directory=str(server_dir))
                    settings = subprocess.run(
                        [CLIENT, "--config-file", str(CONFIG), "--port", str(PORT),
                         *clickhouse_options(run["memory_bytes"], run["threads"]), "--query",
                         "SELECT getSetting('max_threads') AS threads,getSetting('max_memory_usage') AS memory_bytes,"
                         "getSetting('use_query_cache') AS use_query_cache,getSetting('join_algorithm') AS join_algorithm,"
                         "getSetting('max_bytes_before_external_group_by') AS external_group_bytes,"
                         "getSetting('max_bytes_before_external_sort') AS external_sort_bytes,"
                         "getSetting('max_bytes_ratio_before_external_group_by') AS external_group_ratio,"
                         "getSetting('max_bytes_ratio_before_external_sort') AS external_sort_ratio FORMAT JSONEachRow"],
                        check=True, capture_output=True, text=True)
                    effective = json.loads(settings.stdout)
                    if int(effective["threads"]) != run["threads"] or int(effective["memory_bytes"]) != run["memory_bytes"]:
                        raise RuntimeError("ClickHouse did not apply the frozen thread/memory settings")
                    write(directory / "effective-settings.json", effective)
                    write(directory / "ready-processes.json", [
                        dict(pid=pid, status=Path(f"/proc/{pid}/status").read_text())
                        for pid in owned_servers(server_dir)])
                else:
                    temp = directory / "tmp"
                    temp.mkdir()
                    argv = [str(DUCK), "-no-init", "-batch", ":memory:"]
                timed = ["bash", "-c",
                         'TIMEFORMAT=\'{"wall_s":%6R,"user_s":%6U,"system_s":%6S}\'; '
                         'timer=$1; shift; { time "$@"; } 2> "$timer"',
                         "native-client", str(directory / "process.time"), *argv]
                info.update(argv=argv, timed_argv=timed, timeout_budget_sec=1800 + sum(i["case"]["timeout_sec"] for i in items))
                # The shell's own timer must not capture the CLI stderr.
                # A nested exec redirects only the measured client's stderr.
                timed[-len(argv):] = ["bash", "-c", 'errors=$1; shift; exec "$@" 2>"$errors"',
                                     "client-stderr", str(directory / "stderr.log"), *argv]
                info["timed_argv"] = timed
                write(directory / "command.json", info)
                with (directory / "stdin.sql").open("rb") as stdin, (directory / "stdout.log").open("xb") as stdout:
                    child = subprocess.Popen(timed, stdin=stdin, stdout=stdout, stderr=subprocess.PIPE,
                                             env=dict(os.environ, LC_ALL="C", TZ="UTC"), start_new_session=True)
                    try:
                        _, errors = child.communicate(timeout=info["timeout_budget_sec"])
                        info.update(returncode=child.returncode, timed_out=False)
                    except subprocess.TimeoutExpired:
                        stop(child)
                        _, errors = child.communicate()
                        info.update(returncode=child.returncode, timed_out=True)
                    (directory / "launcher.stderr").write_bytes(errors)
                if engine == "duckdb":
                    for index in range(len(items)):
                        subprocess.run(["bash", str(Path(__file__).with_name("watchdog.sh")), "disarm",
                                        str(directory / ("watchdog-" + str(index)))], check=True)
                    fired = [index for index in range(len(items))
                             if (directory / ("watchdog-" + str(index) + ".fired")).exists()]
                    info["statement_deadlines_fired"] = fired
                    if fired:
                        info.update(timed_out=True, timeout_scope="DuckDB statement SIGINT; CLI may exit, no session replay")
                if engine == "clickhouse":
                    write(directory / "finished-processes.json", [
                        dict(pid=pid, status=Path(f"/proc/{pid}/status").read_text())
                        for pid in owned_servers(server_dir)])
                    # Metadata only after all SQL, never inserted into the measured input.
                    log_query = ("SYSTEM FLUSH LOGS; SELECT query_id,type,query_duration_ms,exception_code,read_rows,result_rows,query,"
                                 "memory_usage,peak_threads_usage,length(thread_ids) AS distinct_threads,"
                                 "Settings['max_threads'] AS configured_threads,Settings['max_memory_usage'] AS configured_memory,"
                                 "ProfileEvents['NetworkSendElapsedMicroseconds'] AS network_send_us,"
                                  "ProfileEvents['OSIOWaitMicroseconds'] AS os_io_wait_us,ProfileEvents "
                                 "FROM system.query_log WHERE is_initial_query=1 AND log_comment="
                                 f"'olap-compare-{out.name}-{variant}-{tag}' ORDER BY event_time_microseconds FORMAT JSONEachRow")
                    logs = subprocess.run([CLIENT, "--config-file", str(CONFIG), "--port", str(PORT),
                                           "--multiquery", "--query", log_query], capture_output=True)
                    (directory / "query-log.jsonl").write_bytes(logs.stdout)
                    (directory / "query-log.stderr").write_bytes(logs.stderr)
                elif (directory / "resident-ready.json").exists():
                    info["resident_settings"] = resident.verify_duckdb(
                        directory, variant, DATA, run["threads"],
                        finished_required=not info["timed_out"])
                else:
                    info["preload_error"] = True
                swap_after = resident.swap_snapshot()
                swap_quiet = resident.verify_swap(swap_before, swap_after)
                info.update(resident_ready=not info.get("preload_error", False),
                            swap_before=swap_before, swap_after=swap_after,
                            swap_observed=not swap_quiet, performance_final=False)
                info.update(finished_utc=stamp())
                write(directory / "process.json", info)
            finally:
                if server is not None:
                    cleanup = subprocess.run(ch(f"DROP DATABASE IF EXISTS {resident.DATABASE} SYNC"), capture_output=True)
                    (directory / "resident-drop.stderr").write_bytes(cleanup.stderr)
                    stop(server, server_dir)
                if server_dir is not None:
                    shutil.copytree(server_dir, directory / "server", dirs_exist_ok=True)
            info["stdout_compaction"] = compact_instance(out, info)
            write(directory / "process.json", info)
            actions.write(json.dumps({k: info.get(k) for k in ("index", "engine", "variant", "tag", "returncode", "timed_out", "started_utc", "finished_utc")}) + "\n")
            actions.flush()
            total_index += 1
            print(f"{total_index}/256 {engine}/{variant}/{tag}: rc={info.get('returncode')}, timeout={info.get('timed_out')}", flush=True)
            if info.get("timed_out"):
                # No replacement SQL or session continuation in a new engine.
                print("Client timed out; remaining same-instance items will be marked unexecuted offline.", flush=True)
    no_engines()
    actions.close()
    continuation.verify_evidence(out, policy)
    mismatches = [p for p, h in protected.items() if digest(p) != h]
    write(out / "collection-complete.json", dict(finished_utc=stamp(), instances=total_index,
                                                scheduled_attempts=1260, input_mismatches=mismatches,
                                                preload_amendment=policy))
    if mismatches:
        raise RuntimeError("Protected inputs changed: " + repr(mismatches))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "collect", "resume"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--memory-bytes", type=int, default=MEMORY)
    parser.add_argument("--threads", type=int, default=THREADS)
    parser.add_argument("--continuation-json", type=Path)
    args = parser.parse_args()
    if args.continuation_json is not None and args.action != "resume":
        raise ValueError("A preload amendment is permitted only for an explicit resume")
    if args.action == "prepare":
        prepare(args.out.resolve(), args.memory_bytes, args.threads)
    else:
        collect(args.out.resolve(), resume=args.action == "resume", continuation_path=args.continuation_json)


if __name__ == "__main__":
    main()
