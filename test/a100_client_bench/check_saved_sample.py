#!/usr/bin/env python3
"""Host-only DuckDB comparison of a random sample of complete saved db_cli answers."""
import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess


def sql_string(text):
    return "'" + str(text).replace("'", "''") + "'"


def build_views(manifest, directory):
    columns = {}
    for line in manifest.read_text().splitlines():
        fields = line.split("\t")
        if fields[0] == "column":
            _, name, storage_file, kind, _ = fields
            table = storage_file.rstrip("0123456789")
            columns.setdefault(table, {})[name] = {
                "Int32LE": "INTEGER", "AsciiBoolean": "INTEGER", "FixedText": "VARCHAR",
            }[kind]
    ddl = []
    for table, types in columns.items():
        basename = "date" if table == "DDATE" else table.lower()
        names = ", ".join(types)
        types["__trailing"] = "VARCHAR"
        schema = ", ".join(f"{sql_string(k)}: {sql_string(v)}" for k, v in types.items())
        path = sql_string(directory / f"{basename}.tbl")
        ddl.append(f"CREATE VIEW {table} AS SELECT {names} FROM read_csv({path}, "
                   "delim='|', header=false, auto_detect=false, quote='', escape='', "
                   f"nullstr='\\N', strict_mode=true, columns={{{schema}}});")
    return "\n".join(ddl)


def check_input_identity(directory, expected_file):
    for name, metadata in json.loads(expected_file.read_text()).items():
        path = directory / name
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != metadata["bytes"] or actual != metadata["sha256"]:
            raise RuntimeError(f"Local dbgen source differs from benchmark input: {name}")


def crystal_row(line):
    rest = re.sub(r"^Row \d+: ", "", line, count=1)
    values = []
    while rest:
        if rest.startswith('"'):
            value, end = json.JSONDecoder().raw_decode(rest)
        else:
            end = rest.find(" | ")
            if end < 0:
                end = len(rest)
            token = rest[:end]
            value = None if token == "NULL" else int(token) if re.fullmatch(r"-?\d+", token) else Decimal(token)
        values.append(value)
        if end == len(rest):
            return tuple(values)
        if rest[end:end + 3] != " | ":
            raise ValueError(f"Unexpected result separator in {line!r}")
        rest = rest[end + 3:]
    raise ValueError(f"Empty result line: {line!r}")


def read_crystal(path, full_count):
    body = path.read_text(encoding="utf-8").split("--- Result ---\n", 1)[1]
    lines, footer = body.split("\nRows returned: ", 1)
    if int(footer.splitlines()[0]) != full_count:
        raise ValueError("Stored row count differs from result footer")
    payload = lines.removeprefix("\n").splitlines()
    if payload and payload[0].startswith("Columns: "):
        payload.pop(0)
    return [crystal_row(line) for line in payload] if full_count else []


def oracle_rows(text, columns):
    rows = json.loads(text or "[]", parse_float=Decimal, object_pairs_hook=list)
    if any(len(row) != len(columns) for row in rows):
        raise ValueError("DuckDB row width does not match DESCRIBE")
    # DuckDB CLI 1.5.3 serializes HUGEINT/UHUGEINT as quoted decimals.
    # Use the result schema so a legitimate all-digit TEXT cell stays Text.
    return [tuple(int(value) if value is not None and
                  (kind in ("HUGEINT", "UHUGEINT") or type(value) is bool) else value
                  for (_, value), kind in zip(row, columns)) for row in rows]


def matches(actual, expected):
    if Counter(actual) == Counter(expected):
        return "exact"
    if len(actual) == len(expected) == 1 and len(actual[0]) == len(expected[0]):
        if all(a == b or (isinstance(b, Decimal) and isinstance(a, (int, Decimal))
                         and math.isclose(a, b, rel_tol=1e-13, abs_tol=1e-13))
               for a, b in zip(actual[0], expected[0])):
            return "numeric-tolerance"
    return "different"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "tables", "input-hashes", "duckdb", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--reuse-oracle", type=Path, help="Reuse previously captured DuckDB JSON outputs")
    args = parser.parse_args()
    series = json.loads((args.run / "series.json").read_text())
    records = json.loads((args.run / "attempts.json").read_text())
    cases = {case["id"]: case for case in series["cases"]}
    candidates = [r for r in records if r["phase"] == "cold" and r["outcome"] == "executed"
                  and r["rows_returned"] == r["rows_shown"]
                  and r["query_id"] != "topn_02_order_by_projection"]
    ssb = [r for r in candidates if cases[r["case_id"]]["class_id"] == "07_ssb_standard"]
    other = [r for r in candidates if cases[r["case_id"]]["class_id"] != "07_ssb_standard"]
    rng = random.Random(args.seed)
    sample = rng.sample(ssb, 2) + rng.sample(other, 4)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "sample.json").write_text(json.dumps({
        "seed": args.seed, "population": {"ssb": len(ssb), "other": len(other)},
        "sample": [r["case_id"] for r in sample],
        "scope": "cold answers fully present in the archive; excludes Top-N with ambiguous ties",
    }, indent=2) + "\n")
    check_input_identity(args.tables, args.input_hashes)
    manifest = args.run / "inventory/data/sf20/dataset.manifest"
    setup = "SET threads=4;\nSET memory_limit='8GB';\n" + build_views(manifest, args.tables)
    findings = []
    for record in sample:
        identity = record["case_id"]
        sql_path = (args.run / record["response_file"]).with_name("request-3.sql")
        query = sql_path.read_text().strip()
        command = [str(args.duckdb), "-no-init", "-bail", "-batch", "-json"]
        script = setup + "\n" + query + "\n"
        (args.out / f"{identity}.oracle.sql").write_text(script)
        if args.reuse_oracle:
            if (args.reuse_oracle / f"{identity}.oracle.sql").read_text() != script:
                raise ValueError(f"Cached oracle SQL differs for {identity}")
            stdout = (args.reuse_oracle / f"{identity}.duckdb.stdout").read_text()
            stderr = (args.reuse_oracle / f"{identity}.duckdb.stderr").read_text()
            previous = json.loads((args.reuse_oracle / "findings.json").read_text())
            returncode = next(row["duckdb_returncode"] for row in previous if row["case_id"] == identity)
        else:
            result = subprocess.run(command, input=script, text=True, capture_output=True)
            stdout, stderr, returncode = result.stdout, result.stderr, result.returncode
        (args.out / f"{identity}.duckdb.stdout").write_text(stdout)
        (args.out / f"{identity}.duckdb.stderr").write_text(stderr)
        finding = {"case_id": identity, "duckdb_returncode": returncode}
        if returncode == 0:
            describe = subprocess.run(command, input=f"{setup}\nDESCRIBE {query}\n", text=True,
                                      capture_output=True, check=True)
            (args.out / f"{identity}.duckdb.types.json").write_text(describe.stdout)
            columns = [column["column_type"] for column in json.loads(describe.stdout)]
            expected = oracle_rows(stdout, columns)
            actual = read_crystal(args.run / record["response_file"], record["rows_returned"])
            finding.update(status=matches(actual, expected), db_cli_rows=len(actual), duckdb_rows=len(expected))
        else:
            finding["status"] = "oracle-error"
        findings.append(finding)
        print(json.dumps(finding), flush=True)
    (args.out / "findings.json").write_text(json.dumps(findings, indent=2) + "\n")


if __name__ == "__main__":
    main()
