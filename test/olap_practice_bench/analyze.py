#!/usr/bin/env python3
"""Offline bounded-memory extraction of complete CLI answers and native timings."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys

import run

ROOT = run.ROOT
sys.dont_write_bytecode = True
timing = run.baseline.load("practice_native_timing", "olap_bench/tools/run_olap_bench.py")
typed = run.baseline.load("practice_typed_rows", "test/pcuda_stage1/validate_cli.py")


class BufferedTranscript:
    """Scan large row bodies in native bytes operations, not Python per-row loops."""
    def __init__(self, stream):
        self.stream, self.buffer = stream, b""

    def line(self):
        while b"\n" not in self.buffer:
            data = self.stream.read(1024 * 1024)
            if not data:
                result, self.buffer = self.buffer, b""
                return result
            self.buffer += data
        end = self.buffer.index(b"\n") + 1
        result, self.buffer = self.buffer[:end], self.buffer[end:]
        return result

    def result_chunks(self):
        delimiter = b"\nRows returned: "
        keep = len(delimiter)
        while True:
            position = self.buffer.find(delimiter)
            if position >= 0:
                end = position + 1
                yield self.buffer[:end]
                self.buffer = self.buffer[end:]
                return
            if len(self.buffer) > keep:
                yield self.buffer[:-keep]
                self.buffer = self.buffer[-keep:]
            data = self.stream.read(1024 * 1024)
            if not data:
                raise ValueError("Incomplete result: no Rows returned terminator")
            self.buffer += data


def consume_result(reader, header, target):
    columns_line = reader.line()
    if not columns_line.startswith(b"Columns: "):
        raise ValueError("Missing complete result column header")
    small = bytearray(header + columns_line)
    sample_limit = 2 * 1024 * 1024
    row_digest, full_digest = hashlib.sha256(), hashlib.sha256()
    row_lines = body_bytes = 0
    sink = archive = compressor = None
    if target is not None:
        archive = Path(str(target) + ".partial").open("xb")
        compressor = subprocess.Popen(["zstd", "-q", "-1", "-T1", "-c"],
                                      stdin=subprocess.PIPE, stdout=archive)
        sink = compressor.stdin

    def save(block):
        full_digest.update(block)
        if sink is not None:
            sink.write(block)

    save(header + columns_line)
    try:
        for block in reader.result_chunks():
            row_lines += block.count(b"\n")
            body_bytes += len(block)
            row_digest.update(block)
            save(block)
            if small is not None:
                if len(small) + len(block) <= sample_limit:
                    small.extend(block)
                else:
                    small = None
        count_line = reader.line()
        count = int(count_line.split(b":", 1)[1])
        save(count_line)
        if small is not None:
            small.extend(count_line)
        if sink is not None:
            sink.close()
            sink = None
            if compressor.wait(timeout=120):
                raise ValueError("Complete answer compression failed")
            archive.close()
            Path(str(target) + ".partial").rename(target)
    finally:
        if sink is not None:
            sink.close()
        if compressor is not None and compressor.poll() is None:
            compressor.wait(timeout=120)
        if archive is not None and not archive.closed:
            archive.close()
    record = dict(row_count=count, printed_rows=0 if count == 0 else row_lines,
                  columns=columns_line.decode().strip().split(": ", 1)[1].split(" | "),
                  body_bytes=body_bytes, body_sha256=row_digest.hexdigest(),
                  answer_sha256=full_digest.hexdigest())
    if small is not None:
        columns, rows, total = typed.parse_rows(small.decode("utf-8"))
        record.update(columns=columns, rows=rows)
        if total != count:
            raise ValueError("Inconsistent row count")
    return record


def finish_record(item, process, metadata, result):
    text = "\n".join(metadata)
    metrics = timing.normalize_timing_record(timing.parse_metrics(text))
    record = dict(**{k: v for k, v in item["case"].items() if k != "sql"},
                  phase=item["phase"], trial=item["trial"], process=process["index"],
                  process_tag=process["tag"], **metrics)
    errors = [line for line in metadata if "[ERROR]" in line or "Fatal error:" in line]
    outcome = "executed"
    if errors:
        outcome = "memory-rejected" if any("Insufficient GPU memory" in line or
                  "Memory guard" in line for line in errors) else "sql-error"
    elif result is None:
        outcome = "missing-result"
    elif metrics.get("reported_timing_model") != run.MODEL or not isinstance(
            metrics.get("total_query_ms"), (float, int)):
        outcome = "invalid-timing"
    elif result["row_count"] != result["printed_rows"]:
        outcome = "incomplete-payload"
    record.update(outcome=outcome, errors=errors,
                  zero_module_work=all(metrics.get("module_" + key + "_calls") == 0
                                       for key in run.baseline.EVENTS))
    if result is not None:
        record.update(result)
    return record


def extract_process(out, process, answers):
    directory = out / process["directory"]
    expected = process["items"]
    records, seen = [], []
    current, metadata, result = None, [], None
    with subprocess.Popen(["zstd", "-q", "-d", "-c", str(directory / "stdout.txt.zst")],
                          stdout=subprocess.PIPE) as archive:
        reader = BufferedTranscript(archive.stdout)
        while line := reader.line():
            if line.startswith(run.PREFIX.encode()):
                index = int(line.decode().strip().removeprefix(run.PREFIX).removesuffix("__"))
                if current is not None:
                    records.append(finish_record(expected[current], process, metadata, result))
                seen.append(index)
                current = index if index < len(expected) else None
                metadata, result = [], None
            elif current is not None and line == b"--- Result ---\n":
                identity = expected[current]["case"]["id"]
                target = answers / (identity + ".txt.zst")
                result = consume_result(reader, line, None if target.exists() else target)
            elif current is not None:
                metadata.append(line.decode("utf-8", errors="replace").rstrip("\n"))
        if archive.wait():
            raise ValueError("Transcript decompression failed")
    if seen != list(range(len(expected) + 1)) or len(records) != len(expected):
        raise ValueError("Missing, duplicated, or reordered SQL boundary: " + process["tag"])
    return records


def repeated_digest(value, rows):
    block = (str(value) + "\n").encode() * 1_000_000
    hasher = hashlib.sha256()
    for _ in range(rows // 1_000_000):
        hasher.update(block)
    hasher.update((str(value) + "\n").encode() * (rows % 1_000_000))
    return hasher.hexdigest()


def independent_checks(out, series, records):
    target = out / "analysis" / "oracle"
    target.mkdir()
    binary = Path(series["build"]) / "bench/loader/ssb_reference"
    argv = [str(binary), series["data"]]
    with (target / "reference.json").open("wb") as stdout, (
            target / "reference.stderr").open("wb") as stderr:
        result = subprocess.run(argv, cwd=ROOT, stdout=stdout, stderr=stderr)
    run.write(target / "command.json", dict(argv=argv, returncode=result.returncode,
                                          binary_sha256=run.digest(binary)))
    if result.returncode:
        raise ValueError("Fresh SSB CPU oracle failed")
    reference = json.loads((target / "reference.json").read_text())
    native = run.baseline.load("practice_ssb_oracle", "test/ssb_native_data/validate.py")
    audit = run.baseline.load("practice_physical_audit", "olap_bench/tools/audit_cold_baseline.py")
    physical = audit.PhysicalOracle(Path(series["data"]))
    expected, constants, count = audit.physical_expectations(physical)
    expected["group_02_year_brand_sum_q21_shape"] = dict(
        rows=[[total, year, brand] for year, brand, total in reference["sql"]["q21"]], ordered=False)
    for query, table in (("health_01_count_lineorder", "LINEORDER"),
                         ("health_02_count_customer", "CUSTOMER"), ("health_03_count_part", "PART"),
                         ("health_04_count_supplier", "SUPPLIER"), ("health_05_count_ddate", "DDATE")):
        expected[query] = dict(rows=[[reference["row_counts"][table]]], ordered=False)
    boolean_digests = {value: repeated_digest(value, count) for value in (0, 1)}
    for record in records:
        if record["outcome"] != "executed":
            record["correctness"] = "no-result"
            continue
        query = record["query_id"]
        key = query + "__s" + str(record["statement_index"]) if query == "three_valued_logic" else query
        error, checked = None, True
        if query in native.QUERIES and "rows" in record:
            actual = native.canonical(query, record["columns"], record["rows"])
            if record["row_count"] != len(reference["sql"][query]) or Counter(actual) != Counter(
                    map(tuple, reference["sql"][query])):
                error = "Fresh native Text CPU SSB payload mismatch"
        elif key in expected and "rows" in record:
            error = audit.compare(record, expected[key])
        elif key in constants:
            if record["row_count"] != count or record["body_sha256"] != boolean_digests[constants[key]]:
                error = "Independent complete Boolean payload/count mismatch"
        elif query == "proj_05_select_star_small_dimension" and "rows" in record:
            if record["row_count"] != len(physical.arrays["d_datekey"]):
                error = "Independent DDATE row count mismatch"
            else:
                try:
                    physical.rows(record, "ddate")
                except ValueError as failure:
                    error = str(failure)
        else:
            checked = False
        record["correctness"] = ("oracle-fail" if error else "oracle-pass") if checked else "execution-only"
        if error:
            record["oracle_error"] = error
    run.write(target / "expected.json", dict(expected=expected, constants=constants,
                                            physical_rows=count, boolean_body_sha256=boolean_digests))


def write_tables(out, series, records):
    target = out / "analysis"
    compact = [{k: v for k, v in r.items() if k != "rows"} for r in records]
    with (target / "records.jsonl").open("x") as stream:
        for record in compact:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    metric_fields = ["id", "query_id", "statement_index", "phase", "process", "outcome",
                     "correctness", "row_count", "printed_rows", "total_query_ms", "generated_execute_ms",
                     "host_fetch_ms", "prepare_ms", "codegen_ms", "build_elapsed_ms", "library_load_ms",
                     "sql_to_pcuda_ms", "zero_module_work"] + [
                         "module_" + key + "_calls" for key in run.baseline.EVENTS] + [
                         "module_cache_hits", "module_cache_misses"]
    with (target / "attempts.csv").open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=metric_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(compact)
    table = []
    for case in series["cases"]:
        rows = [r for r in records if r["id"] == case["id"]]
        phases = {r["phase"]: r for r in rows}
        row = dict(id=case["id"], status=case["status"])
        for phase in ("cold", "hot1", "hot2", "hot3", "session-first"):
            result = phases[phase]
            row[phase + "_ms"] = result.get("total_query_ms") if result["outcome"] == "executed" else None
            row[phase + "_status"] = result["outcome"]
        hot = [row[f"hot{i}_ms"] for i in (1, 2, 3)]
        valid_hot = phases["cold"]["outcome"] == "executed" and all(
            value is not None and phases[f"hot{i}"]["zero_module_work"] for i, value in enumerate(hot, 1))
        if valid_hot:
            row.update(hot_median_ms=statistics.median(hot), hot_min_ms=min(hot), hot_max_ms=max(hot))
        row["correctness"] = ";".join(sorted({r["correctness"] for r in rows}))
        row["cold_compiler_calls"] = phases["cold"].get("module_compiler_calls")
        row["session_compiler_calls"] = phases["session-first"].get("module_compiler_calls")
        row["session_plan_codegen_calls"] = phases["session-first"].get("module_plan_codegen_calls")
        row["session_module_hits"] = phases["session-first"].get("module_cache_hits")
        table.append(row)
    fields = list(dict.fromkeys(k for row in table for k in row))
    with (target / "summary.csv").open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    summary = dict(attempts=len(records), processes=series["processes"],
                   outcomes=dict(Counter(r["outcome"] for r in records)),
                   correctness=dict(Counter(r["correctness"] for r in records)),
                   ssb_checks=dict(Counter(r["correctness"] for r in records
                                          if r["class_id"] == "07_ssb_standard")),
                   repeats_without_module_work=sum(r["phase"].startswith("hot") and
                       r["outcome"] == "executed" and r["zero_module_work"] for r in records),
                   full_answers=len(list((out / "answers").glob("*.txt.zst"))),
                   finished_utc=run.stamp(), table=table)
    run.write(target / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "table"}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=Path, required=True)
    args = parser.parse_args()
    out = args.series.resolve()
    if not (out / "collection-complete.json").is_file():
        raise ValueError("Do not analyze while measured processes are active")
    series = json.loads((out / "series.json").read_text())
    run.baseline.ensure_pristine_inputs(series)
    (out / "analysis").mkdir()
    answers = out / "answers"
    answers.mkdir()
    paths = sorted((out / "processes").glob("*/process.json"),
                   key=lambda p: json.loads(p.read_text())["index"])
    if len(paths) != series["processes"]:
        raise ValueError("Process count differs from the frozen schedule")
    records = []
    for path in paths:
        process = json.loads(path.read_text())
        records.extend(extract_process(out, process, answers))
        print(f"Extracted {process['index']+1}/67: {process['tag']}", flush=True)
    if len(records) != series["expected_attempts"]:
        raise ValueError("Wrong number of SQL attempts")
    independent_checks(out, series, records)
    write_tables(out, series, records)


if __name__ == "__main__":
    main()
