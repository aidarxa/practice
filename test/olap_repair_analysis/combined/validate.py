#!/usr/bin/env python3
"""Полные независимые проверки принятой связки; не запускать во время измерений."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from projection_oracle import ProjectionOracle, ExpectedProjection, SQL

ROOT = Path(__file__).resolve().parents[3]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "olap_bench/tools"))
import cold_baseline as baseline
import audit_cold_baseline as audit
import validate_cold_baseline as validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run, target = args.run.resolve(), args.output.resolve()
    for sub in ("corpus-v1", "seven-full-v1"):
        if not (run / sub / "collection-complete.json").is_file():
            raise ValueError("GPU correctness collection is incomplete: " + sub)
    target.mkdir()
    command = [str(ROOT / "build/pcuda-release/bench/loader/ssb_reference"), str(ROOT / "data/ssb/sf10")]
    with (target / "reference.json").open("w") as out, (target / "reference.stderr").open("w") as err:
        process = subprocess.run(command, cwd=ROOT, stdout=out, stderr=err)
    baseline.write_json(target / "reference.command.json", dict(command=command, returncode=process.returncode))
    if process.returncode:
        raise ValueError("Fresh CPU SSB reference failed")
    reference = json.loads((target / "reference.json").read_text())
    native = validation.load("combined_native", "test/ssb_native_data/validate.py")
    physical = audit.PhysicalOracle(ROOT / "data/ssb/sf10")
    complete, constants, fact_count = audit.physical_expectations(physical)
    complete["group_02_year_brand_sum_q21_shape"] = dict(
        rows=[[total, year, brand] for year, brand, total in reference["sql"]["q21"]], ordered=False)
    parameters = json.loads((ROOT / "build/olap-repair-analysis/memory-20261205-v1/parameters-v1/expected.json").read_text())
    for name in ("custom2", "custom4"):
        complete[name] = dict(rows=parameters[name + "-original"]["rows"], ordered=False)
    counts = {kind: physical.count(kind) for kind in ("ddate", "customer-region", "same-nation")}
    tables = dict(zip(("health_01_count_lineorder", "health_02_count_customer", "health_03_count_part",
                       "health_04_count_supplier", "health_05_count_ddate"),
                      ("LINEORDER", "CUSTOMER", "PART", "SUPPLIER", "DDATE")))
    typed = baseline.load("combined_rows", "test/pcuda_stage1/validate_cli.py")
    timing = baseline.load("combined_timing", "olap_bench/tools/run_olap_bench.py")
    cases = {c["id"]: c for c in json.loads((run / "corpus-v1/cases.json").read_text())}
    collection = json.loads((run / "corpus-v1/collection-complete.json").read_text())
    records = []
    for directory in map(Path, collection["directories"]):
        config = json.loads((directory / "command.json").read_text())
        segments = baseline.segments((directory / "stdout.txt").read_text(), len(config["items"]))
        for i, item in enumerate(config["items"]):
            case = cases[item["case_id"]]
            text = segments[i] or ""
            metrics = timing.parse_metrics(text)
            columns, rows, row_count = typed.parse_rows(text)
            if "[ERROR]" in text:
                raise ValueError("Unexpected SQL refusal in the accepted set")
            record = dict(directory=str(directory), **item, query_id=case["query_id"],
                          id=case["query_id"] + "__s" + str(case["statement_index"]),
                          columns=columns, rows=[list(r) for r in rows], row_count=row_count,
                          reuse=config["reuse"], metrics=metrics, scope=None,
                          zero_module_work=all(metrics.get("module_" + key + "_calls") == 0 for key in baseline.EVENTS))
            query, key = record["query_id"], record["id"]
            if query in SQL:
                record["scope"] = "projection-pending-full-oracle"
            elif query in native.QUERIES:
                want = reference["sql"][query]
                if row_count != len(want) or Counter(native.canonical(query, columns, rows)) != Counter(map(tuple, want)):
                    raise ValueError("Fresh CPU SSB mismatch: " + query)
                record["scope"] = "ssb-complete"
            elif query in tables:
                if row_count != 1 or rows != [(reference["row_counts"][tables[query]],)]:
                    raise ValueError("Native table count mismatch")
                record["scope"] = "table-count"
            elif query in complete or key in complete:
                error = audit.compare(record, complete[query if query in complete else key])
                if error:
                    raise ValueError(query + ": " + error)
                record["scope"] = "complete"
            elif query in constants or key in constants:
                value = constants[query if query in constants else key]
                if row_count != fact_count or any(row != (value,) for row in rows):
                    raise ValueError("Boolean/count mismatch")
                record["scope"] = "constant-and-count"
            else:
                kind = ("ddate" if query == "proj_05_select_star_small_dimension" else
                        "customer-region" if query in ("proj_join_02_star_customer", "stress_01_wide_star_customer") else
                        "same-nation" if query == "stress_02_wide_star_customer_supplier" else None)
                if kind is None:
                    raise ValueError("No independent oracle for " + query)
                if row_count != counts[kind]:
                    raise ValueError("Independent full wide count mismatch")
                physical.rows(record, kind)
                record["scope"] = "wide-count-and-visible-payload"
            if item["trial"] and not record["zero_module_work"]:
                raise ValueError("Immediate repeat unexpectedly rebuilt modules")
            records.append(record)
    projection = ProjectionOracle(physical.arrays)
    full_checks = []
    for query in SQL:
        case = next(c for c in cases.values() if c["query_id"] == query)
        expected = ExpectedProjection(projection, query, case["sql"])
        for reuse in ("off", "on"):
            directory = run / "seven-full-v1" / (reuse + "-" + query)
            for repeat in range(2):
                result = expected.check_complete(directory / "result" / str(repeat))
                full_checks.append(dict(query=query, reuse=reuse, repeat=repeat, **result))
        for record in records:
            if record["query_id"] == query:
                expected.check_window(record)
                record["scope"] = "projection-visible-and-count; full-answers-checked-separately"
        print(query, "4 complete CPU results and all corpus windows match", flush=True)
    report = dict(success=True, corpus_attempts=len(records), corpus_verified=len(records),
                  previous_execution_only_full_answers=len(full_checks),
                  previous_execution_only_cells=sum(r["cells"] for r in full_checks),
                  ssb_answers=sum(r["scope"] == "ssb-complete" for r in records),
                  ready_without_module_work=sum(r["trial"] > 0 and r["zero_module_work"] for r in records),
                  scope="Complete small results; full wide counts and all visible cells; seven projection forms additionally checked in full. Not all wide payloads are exported by corpus CLI.")
    baseline.write_json(target / "records.json", records)
    baseline.write_json(target / "full-projections.json", full_checks)
    baseline.write_json(target / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
