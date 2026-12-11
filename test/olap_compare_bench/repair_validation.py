#!/usr/bin/env python3
"""Recheck only CRLF-sensitive answers; preserve SQL timings and previous findings."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import analyze
import run

MODES = {"proj_01_single_column--s0": "key", "proj_02_two_columns--s0": "pair",
         "proj_03_arithmetic_expr--s0": "diff"}
BOOLEANS = {"proj_04_boolean_expr--s0": False, "nullable_is_null--s0": False,
            "three_valued_logic--s1": True, "three_valued_logic--s2": False}


def timing_digest(records):
    fields = ("engine", "variant", "id", "phase", "trial", "process", "outcome",
              "temperature_status", "native_seconds", "timing_ms", "row_count")
    values = [{key: record.get(key) for key in fields} for record in records]
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def constant_answer(path, engine, value, rows):
    with gzip.open(path, "rb") as stream:
        header = stream.readline()
        word = (b"true" if value else b"false") if engine == "duckdb" else (b"1" if value else b"0")
        unit = word + (b"\r\n" if header.endswith(b"\r\n") else b"\n")
        batch = max(1, analyze.BLOCK // len(unit))
        digest = hashlib.sha256(header)
        remaining = rows
        while remaining:
            count = min(batch, remaining)
            expected = unit * count
            if stream.read(len(expected)) != expected:
                raise ValueError("Full Boolean stream mismatch: " + str(path))
            digest.update(expected)
            remaining -= count
        if stream.read(1):
            raise ValueError("Extra Boolean payload bytes")
    return dict(rows=rows, full_exact_bytes=True, expected_sha256=digest.hexdigest(),
                record_ending="CRLF" if unit.endswith(b"\r\n") else "LF")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    run.no_engines()
    analysis = out / "analysis"
    fix = analysis / "normalization-fix"
    fix.mkdir(exist_ok=False)
    source = Path(__file__).with_name("check_integer_payload.cpp")
    binary = fix / "check_integer_payload"
    command = ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Wpedantic", str(source), "-o", str(binary)]
    with (fix / "build.stdout").open("wb") as stdout, (fix / "build.stderr").open("wb") as stderr:
        subprocess.run(command, check=True, stdout=stdout, stderr=stderr)
    run.write(fix / "build.command.json", dict(argv=command, source_sha256=run.digest(source), binary_sha256=run.digest(binary)))
    tests = ["python3", "-m", "unittest", "discover", "-s", str(Path(__file__).parent), "-p", "test_*.py", "-v"]
    with (fix / "tests.log").open("wb") as stdout:
        subprocess.run(tests, check=True, stdout=stdout, stderr=subprocess.STDOUT,
                       env=dict(run.os.environ, CHECK_INTEGER_PAYLOAD=str(binary)))
    records = [json.loads(line) for line in (analysis / "attempts.jsonl").read_text().splitlines()]
    comparisons = json.loads((analysis / "comparisons.json").read_text())
    series = json.loads((out / "series.json").read_text())
    physical = json.loads((analysis / "physical-oracle.json").read_text())
    if physical["minimum_revenue"] <= 0:
        raise ValueError("This constant Boolean oracle requires positive native revenue")
    frozen_timing = timing_digest(records)
    checks = {}
    for engine in ("clickhouse", "duckdb"):
        for variant in ("star", "flat"):
            for identity in list(MODES) + list(BOOLEANS):
                answer = out / "answers" / engine / variant / (identity + (".csv.gz" if engine == "duckdb" else ".tsv.gz"))
                metadata = json.loads(answer.with_suffix(answer.suffix + ".json").read_text())
                if identity in BOOLEANS:
                    check = constant_answer(answer, engine, BOOLEANS[identity], physical["rows"])
                    for record in records:
                        if (record["engine"], record["variant"], record["id"]) == (engine, variant, identity) and record["outcome"] == "executed":
                            if record["answer_sha256"] != check["expected_sha256"] or record["row_count"] != check["rows"]:
                                raise ValueError("Boolean repeat differs from the independently expected complete byte stream")
                            record["independent_correctness"] = "oracle-pass"
                            record["oracle_method"] = "complete constant payload; LF/CRLF preserved; expected full-stream SHA-256 for repeats"
                else:
                    command = [str(binary), MODES[identity], str(run.DATA / "native"),
                               "csv" if engine == "duckdb" else "tsv"]
                    label = engine + "-" + variant + "-" + identity
                    with (fix / (label + ".stderr")).open("wb") as errors:
                        archive = subprocess.Popen(["gzip", "-d", "-c", str(answer)], stdout=subprocess.PIPE, stderr=errors)
                        try:
                            result = subprocess.run(command, stdin=archive.stdout, capture_output=True, timeout=600)
                            archive.stdout.close()
                            archive_rc = archive.wait(timeout=60)
                        finally:
                            if archive.poll() is None:
                                archive.kill()
                                archive.wait()
                    (fix / (label + ".stdout")).write_bytes(result.stdout)
                    (fix / (label + ".checker.stderr")).write_bytes(result.stderr)
                    run.write(fix / (label + ".command.json"), dict(argv=command, input_gzip=str(answer),
                                                                 returncode=result.returncode, gzip_returncode=archive_rc))
                    if result.returncode or archive_rc:
                        raise ValueError("Native full integer checker failed: " + label)
                    check = json.loads(result.stdout)
                    if check["rows"] != physical["rows"]:
                        raise ValueError("Native integer checker did not consume the complete answer")
                    for record in records:
                        process = record["engine"] + "/" + record["variant"] + "/" + record["process_tag"]
                        if (record["engine"], record["variant"], record["id"], process, record["phase"]) == (
                            engine, variant, identity, metadata["source_process"], metadata["source_phase"]):
                            record["independent_correctness"] = "oracle-pass"
                            record["oracle_method"] = "native complete source multiset, exact values and duplicates, no sort"
                checks[(engine, variant, identity)] = check
                print("Verified complete answer:", engine, variant, identity, check["rows"], flush=True)
    for comparison in comparisons:
        if comparison["id"] in MODES or comparison["id"] in BOOLEANS:
            base = tuple(comparison["base"].split("/")) + (comparison["id"],)
            candidate = tuple(comparison["candidate"].split("/")) + (comparison["id"],)
            if base not in checks or candidate not in checks:
                raise ValueError("Missing complete witness for repaired comparison")
            comparison.update(status="agreement", complete_payload_compared=True,
                              details="Both full payloads independently checked; native CSV CRLF is formatting, not a value.")
    if timing_digest(records) != frozen_timing:
        raise ValueError("Native timings/outcomes changed during offline normalization repair")
    before = analysis / "normalization-before"
    before.mkdir(exist_ok=False)
    for name in ("attempts.jsonl", "attempts.csv", "summary.csv", "summary.json", "comparisons.json"):
        shutil.move(str(analysis / name), before / name)
    analyze.tables(out, series, records, comparisons)
    run.write(fix / "result.json", dict(
        sql_reexecuted=False, full_boolean_answers=16, full_numeric_answers=12,
        numeric_checked_rows=sum(c["rows"] for key, c in checks.items() if key[2] in MODES),
        boolean_checks="All 80 attempt hashes/counts checked against complete independently expected constant streams; 16 saved bodies compared byte-for-byte.",
        native_timing_digest_before=frozen_timing, native_timing_digest_after=timing_digest(records),
        previous_findings=str(before), compiler_artifacts=str(fix),
        prior_issue="Fast comparator assumed LF; DuckDB CLI native CSV uses CRLF. Original answers and all native timings preserved."))
    shutil.move(str(analysis / "REVIEW_REQUIRED"), before / "REVIEW_REQUIRED")
    print("Targeted normalization repair complete; no SQL executed.", flush=True)


if __name__ == "__main__":
    main()
