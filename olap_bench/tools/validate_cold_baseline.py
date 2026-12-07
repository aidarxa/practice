#!/usr/bin/env python3
"""Offline independent native SSB + physical wide-row validation of a baseline.

Run only after the whole collection finishes. SQL/device helpers are not used
to compute expected results. Coverage of the rest of the manifest is explicit.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True


def load(name, path):
    sys.path.insert(0, str((ROOT / path).parent))
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=Path, required=True)
    args = parser.parse_args()
    out = args.series.resolve()
    if not (out / "collection-complete.json").is_file():
        raise ValueError("Do not run a CPU oracle before ALL measured processes finish")
    series = json.loads((out / "series.json").read_text())
    target = out / "oracle"
    target.mkdir(exist_ok=False)
    reference = Path(series["build"]) / "bench/loader/ssb_reference"
    argv = [str(reference), series["data"]]
    with (target / "reference.json").open("wb") as stdout, (target / "reference.stderr").open("wb") as stderr:
        process = subprocess.run(argv, cwd=ROOT, stdout=stdout, stderr=stderr)
    (target / "command.json").write_text(json.dumps(
        dict(argv=argv, returncode=process.returncode, binary_sha256=hashlib.sha256(reference.read_bytes()).hexdigest()),
        ensure_ascii=False, indent=2) + "\n")
    if process.returncode:
        raise ValueError("Fresh independent SSB oracle failed")
    expected = json.loads((target / "reference.json").read_text())
    native = load("baseline_native_oracle", "test/ssb_native_data/validate.py")
    wide_module = load("baseline_wide_oracle", "test/pcuda_stage7_text/validate_manifest.py")
    wide = wide_module.PhysicalOracle(Path(series["data"]))
    counts = {kind: wide.count(kind) for kind in ("ddate", "customer-region", "same-nation")}
    attempted, passed, errors, remaining = Counter(), Counter(), [], Counter()
    complete_repeats, checked_visible = 0, 0
    table_counts = {
        "health_01_count_lineorder": "LINEORDER", "health_02_count_customer": "CUSTOMER",
        "health_03_count_part": "PART", "health_04_count_supplier": "SUPPLIER",
        "health_05_count_ddate": "DDATE",
    }
    with (out / "analysis/records.jsonl").open() as source, (target / "checks.jsonl").open("x") as stream:
        for line in source:
            row = json.loads(line)
            if row["outcome"] != "executed":
                continue
            query = row["query_id"]
            kind = ("ddate" if query == "proj_05_select_star_small_dimension" else
                    "customer-region" if query in ("proj_join_02_star_customer", "stress_01_wide_star_customer") else
                    "same-nation" if query == "stress_02_wide_star_customer_supplier" else None)
            scope = ("ssb-full" if query in native.QUERIES else "native-row-count" if query in table_counts
                     else "physical-visible-and-count" if kind else None)
            if scope is None:
                remaining[query] += 1
                continue
            attempted[scope] += 1
            entry = {k: row[k] for k in ("process", "directory", "id", "trial", "scenario", "reuse", "traces")}
            entry.update(scope=scope, success=False)
            try:
                if scope == "ssb-full":
                    actual = native.canonical(query, row["columns"], row["rows"])
                    want = expected["sql"][query]
                    if row["row_count"] != len(want) or Counter(actual) != Counter(map(tuple, want)):
                        raise ValueError("Fresh native CPU SSB payload mismatch")
                elif scope == "native-row-count":
                    if row["row_count"] != 1 or row["rows"] != [[expected["row_counts"][table_counts[query]]]]:
                        raise ValueError("Independent native physical table count mismatch")
                else:
                    if row["row_count"] != counts[kind]:
                        raise ValueError("Independent full physical row-count mismatch")
                    wide.rows(row, kind)
                entry.update(success=True, visible_rows_checked=len(row["rows"]))
                passed[scope] += 1
                checked_visible += len(row["rows"])
                if row["trial"] > 0 and row["zero_module_work"]:
                    complete_repeats += 1
            except (ValueError, KeyError, IndexError) as error:
                entry["error"] = str(error)
                errors.append(entry)
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    result = dict(success=not errors and bool(attempted), attempted=dict(attempted), passed=dict(passed),
                  errors=errors, visible_rows_checked=checked_visible, checked_repeats_without_module_work=complete_repeats,
                  remaining_execution_only=dict(remaining),
                  row_counts=expected["row_counts"], wide_counts=counts,
                  scope="Fresh CPU oracle for all executed 13 SSB, five table counts; full counts/every visible cell of four wide/star forms. Other queries retain execution-only status, not SQL-correctness approval. No full 60M-row CPU materialization.",
                  q11="SQL includes 1994-01-01. No old numeric-reference exception or rewrite.")
    (target / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "remaining_execution_only"}, ensure_ascii=False, indent=2))
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
