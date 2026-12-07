#!/usr/bin/env python3
"""Export compact, portable baseline evidence without modifying the raw series."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "olap_bench/tools"))
from summarize_cold_baseline import METRICS, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    series = args.series.resolve()
    output = args.out.resolve()
    read = lambda name: json.loads((series / name).read_text())
    run, audit = read("series.json"), read("audit/report.json")
    if not audit["complete"] or not audit["protected_inputs_unchanged"]:
        raise ValueError("A complete preservation/semantic audit is required")
    output.mkdir(parents=True, exist_ok=False)
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in
              (series / "series.json", series / "analysis/report.json", series / "oracle/report.json",
               series / "audit/report.json", series / "summary/queries.json", series / "summary/comparisons.json",
               Path(__file__))}
    checks = defaultdict(Counter)
    for folder in ("oracle", "audit"):
        with (series / folder / "checks.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                checks[row["id"]]["passed" if row["success"] else "failed"] += 1
    queries = read("summary/queries.json")
    failures = read("summary/failures.json")
    errors = defaultdict(list)
    for row in failures:
        errors[row["id"]].append(row["detail"])
    verdicts = {}
    for case in run["cases"]:
        identity = case["id"]
        counts = checks[identity]
        verdicts[identity] = (
            "oracle-mismatch" if counts["failed"] else
            "oracle-pass" if counts["passed"] else
            "memory-rejected" if errors[identity] and all("Insufficient GPU memory" in v for v in errors[identity]) else
            "sql-rejected" if errors[identity] else "execution-only")
    indexed = {(row["id"], row["scenario"], row["reuse"], row["traces"], row["phase"]): row for row in queries}
    rows = []
    for case in run["cases"]:
        for scenario in ("isolated", "single-session"):
            for reuse in (False, True):
                first = indexed[case["id"], scenario, reuse, False, "first"]
                repeat = indexed[case["id"], scenario, reuse, False, "repeat"]
                row = dict(id=case["id"], query_id=case["query_id"], path=case["path"],
                           statement_index=case["statement_index"], declared_status=case["status"],
                           correctness=verdicts[case["id"]], scenario=scenario, reuse=reuse,
                           first_processes=first["independent_processes"], repeat_processes=repeat["independent_processes"],
                           oracle_attempts=dict(checks[case["id"]]), first_outcomes=first["outcomes"],
                           repeat_outcomes=repeat["outcomes"])
                for field in METRICS:
                    for boundary in ("median", "min", "max"):
                        row["first_" + field + "_" + boundary] = first.get(field + "_" + boundary)
                for boundary in ("median", "min", "max"):
                    row["repeat_summary_ms_" + boundary] = repeat.get("total_query_ms_" + boundary)
                row["first_compiler_calls"] = first["module_compiler_calls_range"].get("median")
                row["repeat_calls_without_module_work"] = repeat["all_calls_without_module_work"]
                rows.append(row)
    with (output / "all-queries.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, dict) else value
                             for key, value in row.items()})
    shutil.copyfile(series / "summary/comparisons.csv", output / "paired-comparisons.csv")
    processes = read("summary/processes.json")
    startup = []
    for case in run["cases"]:
        for reuse in (False, True):
            selected = [p for p in processes if p["scenario"] == "isolated" and p["reuse"] == reuse
                        and not p["traces"] and p["first_result_case"] == case["id"]]
            startup.append(dict(id=case["id"], reuse=reuse, intervals={
                field: stats([p.get(field) for p in selected]) for field in (
                    "startup_ms", "data_load_ms", "main_to_first_result_ms", "process_start_to_first_result_ms",
                    "process_wall_ms", "process_user_ms", "process_system_ms")}))
    # Sum traces only across distinct modules, not nested phase intervals.
    trace_per_process = defaultdict(lambda: defaultdict(float))
    for trace in read("analysis/compiler-traces.json"):
        for field in ("ExecuteCompiler", "Total Frontend", "Total Backend", "ExecuteLinker"):
            if field in trace["summary_ms"]:
                trace_per_process[trace["process"]][field] += trace["summary_ms"][field]
    trace_by_query = {}
    for case in run["cases"]:
        selected = [p for p in processes if p["scenario"] == "isolated" and not p["reuse"]
                    and p["traces"] and p["first_result_case"] == case["id"]]
        trace_by_query[case["id"]] = {
            field: stats([trace_per_process[p["index"]].get(field) for p in selected])
            for field in ("ExecuteCompiler", "Total Frontend", "Total Backend", "ExecuteLinker")}
    frontend = []
    residuals = []
    ssb_shares = defaultdict(list)
    with (series / "analysis/records.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["outcome"] != "executed":
                continue
            frontend.append(row["sql_to_pcuda_ms"])
            if row["trial"] == 0 and row["scenario"] == "isolated" and not row["reuse"] and not row["traces"]:
                components = ("prepare_ms", "codegen_ms", "build_elapsed_ms",
                              "library_load_ms", "generated_execute_ms", "host_fetch_ms")
                residuals.append(row["total_query_ms"] - sum(row[field] for field in components))
                if row["query_id"] in ("q11", "q12", "q13", "q21", "q22", "q23", "q31", "q32", "q33", "q34", "q41", "q42", "q43"):
                    for field in components:
                        ssb_shares[(row["id"], field)].append(row[field]/row["total_query_ms"]*100)
    metadata = dict(
        source_series=str(series.relative_to(ROOT)), source_sha256=hashes,
        configuration=dict(sessions=run["sessions"], trials=run["trials"], limit=run["limit"],
                           timing_model=run["timing_model"], caches=run["caches"], fetch=run["fetch"]),
        execution=read("analysis/report.json"), audit=audit, original_oracle=read("oracle/report.json"),
        statement_verdicts=verdicts, verdict_counts=dict(Counter(verdicts.values())),
        sql_to_pcuda_ms=stats(frontend), isolated_first_component_residual_ms=stats(residuals),
        ssb_component_percent={identity: {field: stats(ssb_shares[identity, field]) for field in (
            "prepare_ms", "codegen_ms", "build_elapsed_ms", "library_load_ms", "generated_execute_ms", "host_fetch_ms")}
            for identity in sorted({identity for identity, field in ssb_shares})},
        process_startup=startup, diagnostic_s1_traces_ms=trace_by_query,
        native_process_wall_sum_seconds=sum(p.get("process_wall_ms", 0) for p in processes)/1000,
        protected_sha256=run["protected_sha256"],
        note="oracle-pass may cover complete count plus visible payloads only; oracle-mismatch and execution-only timings are retained, not approved SQL latency.")
    (output / "baseline.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    print(json.dumps({key: metadata[key] for key in ("source_series", "verdict_counts", "sql_to_pcuda_ms")}, indent=2))


if __name__ == "__main__":
    main()
