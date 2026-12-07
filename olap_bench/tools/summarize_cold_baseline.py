#!/usr/bin/env python3
"""Offline paired statistics for the complete baseline; never starts GPU work."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
METRICS = (
    "total_query_ms", "sql_to_pcuda_ms", "prepare_ms", "codegen_ms",
    "build_elapsed_ms", "compile_wall_sum_ms", "compile_user_sum_ms", "compile_system_sum_ms",
    "link_wall_sum_ms", "link_user_sum_ms", "link_system_sum_ms",
    "library_load_ms", "generated_execute_ms", "host_fetch_ms",
)
EVENTS = ("plan_codegen", "module_codegen", "compiler", "linker", "loads", "symbols")


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def stats(values):
    values = [v for v in values if number(v)]
    return (dict(n=len(values), median=statistics.median(values), min=min(values), max=max(values))
            if values else dict(n=0))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def csv_file(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                             if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})


def process_samples(records, phase, trials):
    """Keep process/block as the unit; a partial ready sequence is not eight repeats."""
    grouped = defaultdict(list)
    for row in records:
        if (row["trial"] == 0) == (phase == "first"):
            grouped[row["block"]].append(row)
    expected = {0} if phase == "first" else set(range(1, trials))
    samples = {}
    for block, rows in grouped.items():
        if (len(rows) != len(expected) or {r["trial"] for r in rows} != expected
                or any(r["outcome"] != "executed" for r in rows)):
            continue
        samples[block] = {
            field: statistics.median(r[field] for r in rows)
            for field in METRICS if all(number(r.get(field)) for r in rows)
        }
        samples[block]["zero_module_work"] = all(r["zero_module_work"] for r in rows)
    return samples


def paired(before, after, metric):
    pairs = []
    for block in sorted(before.keys() & after.keys()):
        left, right = before[block].get(metric), after[block].get(metric)
        if number(left) and number(right):
            pairs.append(dict(block=block, before=left, after=right, delta=right-left,
                              percent=(right/left-1)*100 if left > 0 else None))
    return dict(pairs=pairs, delta=stats([p["delta"] for p in pairs]),
                percent=stats([p["percent"] for p in pairs]),
                after_faster=sum(p["delta"] < 0 for p in pairs),
                after_slower=sum(p["delta"] > 0 for p in pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=Path, required=True)
    args = parser.parse_args()
    out = args.series.resolve()
    if not (out / "collection-complete.json").is_file():
        raise ValueError("Offline summaries require a complete, stopped collection")
    series = json.loads((out / "series.json").read_text())
    report = json.loads((out / "analysis/report.json").read_text())
    if (report["processes"] != series["expected_processes"] or
            report["attempts"] != series["expected_attempts"]):
        raise ValueError("Process/statement coverage differs from the frozen schedule")
    target = out / "summary"
    target.mkdir(exist_ok=False)
    (target / "summarizer.py").write_bytes(Path(__file__).read_bytes())
    groups, counts, errors = defaultdict(list), defaultdict(Counter), defaultdict(Counter)
    by_process = defaultdict(list)
    all_outcomes, status_outcomes = Counter(), defaultdict(Counter)
    diagnostics = Counter()
    first_fractions = defaultdict(list)
    with (out / "analysis/records.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row["id"], row["scenario"], row["reuse"], row["traces"]
            # Payloads remain losslessly in records.jsonl, not in this statistics pass.
            row.pop("rows", None)
            row.pop("columns", None)
            groups[key].append(row)
            by_process[row["process"]].append(row)
            counts[key][row["outcome"]] += 1
            all_outcomes[row["outcome"]] += 1
            status_outcomes[row["status"]][row["outcome"]] += 1
            if row["outcome"] != "executed":
                errors[key][row.get("detail", "")] += 1
            if row["outcome"] == "executed" and row["trial"] == 0 and not row["traces"]:
                total = row["total_query_ms"]
                components = ("prepare_ms", "codegen_ms", "build_elapsed_ms",
                              "library_load_ms", "generated_execute_ms", "host_fetch_ms")
                if total > 0 and all(number(row.get(k)) for k in components):
                    residual = total - sum(row[k] for k in components)
                    row["observed_residual_ms"] = residual
                    for component in components:
                        first_fractions[(row["scenario"], row["reuse"], component)].append(row[component]/total*100)
                    first_fractions[(row["scenario"], row["reuse"], "observed_residual_ms")].append(residual/total*100)

    oracle_path = out / "oracle/checks.jsonl"
    oracle = defaultdict(Counter)
    if oracle_path.is_file():
        with oracle_path.open() as stream:
            for line in stream:
                check = json.loads(line)
                key = (check["id"], check["scenario"], check["reuse"], check["traces"],
                       "first" if check["trial"] == 0 else "repeat")
                oracle[key]["passed" if check["success"] else "failed"] += 1

    cases = {case["id"]: case for case in series["cases"]}
    sampled = {(key, phase): process_samples(rows, phase, series["trials"])
               for key, rows in groups.items() for phase in ("first", "repeat")}
    query_rows, comparisons, failure_rows = [], [], []
    for key, rows in sorted(groups.items()):
        identity, scenario, reuse, traces = key
        for phase in ("first", "repeat"):
            samples = sampled[key, phase]
            row = dict(id=identity, query_id=cases[identity]["query_id"], class_id=cases[identity]["class_id"],
                       declared_status=cases[identity]["status"], scenario=scenario, reuse=reuse,
                       traces=traces, phase=phase, independent_processes=len(samples),
                       outcomes=dict(Counter(r["outcome"] for r in rows
                                             if (r["trial"] == 0) == (phase == "first"))),
                       all_calls_without_module_work=sum(sample["zero_module_work"] for sample in samples.values()),
                       oracle=dict(oracle[(*key, phase)]))
            for metric in METRICS:
                for field, value in stats([sample.get(metric) for sample in samples.values()]).items():
                    row[metric + "_" + field] = value
            selected = [r for r in rows if (r["trial"] == 0) == (phase == "first") and r["outcome"] == "executed"]
            for event in EVENTS:
                field = "module_" + event + "_calls"
                row[field + "_sum"] = sum(r.get(field, 0) for r in selected)
                row[field + "_range"] = stats([r.get(field) for r in selected])
            row["row_counts"] = sorted({r["row_count"] for r in selected})
            query_rows.append(row)
        for detail, n in errors[key].items():
            failure_rows.append(dict(id=identity, declared_status=cases[identity]["status"], scenario=scenario,
                                     reuse=reuse, traces=traces, attempts=n, detail=detail))

    for identity in cases:
        for scenario in ("isolated", "single-session"):
            for phase in ("first", "repeat"):
                tests = [
                    ("reuse-off-to-on/plain", (False, False), (True, False)),
                    ("reuse-off-to-on/traced", (False, True), (True, True)),
                    ("plain-to-traced/reuse-off", (False, False), (False, True)),
                    ("plain-to-traced/reuse-on", (True, False), (True, True)),
                ]
                for label, left, right in tests:
                    before = sampled.get(((identity, scenario, *left), phase), {})
                    after = sampled.get(((identity, scenario, *right), phase), {})
                    for metric in METRICS:
                        comparison = paired(before, after, metric)
                        comparisons.append(dict(id=identity, scenario=scenario, phase=phase,
                                                comparison=label, metric=metric, **comparison))

    process_rows = []
    processes = json.loads((out / "analysis/processes.json").read_text())
    for process in processes:
        rows = by_process[process["index"]]
        successes = [r for r in rows if r["outcome"] == "executed"]
        first = next((r for r in successes if number(r.get("main_to_first_result_ms"))), None)
        observer = process.get("first_result") or {}
        row = dict(index=process["index"], block=process["block"], scenario=process["scenario"],
                   reuse=process["reuse"], traces=process["traces"], directory=process["directory"],
                   returncode=process["returncode"], timed_out=process["timed_out"],
                   attempted=len(rows), executed=len(successes), outcomes=dict(Counter(r["outcome"] for r in rows)),
                   first_result_case=first["id"] if first else None, **observer)
        row.update({"process_" + k: v for k, v in process.get("native_process_ms", {}).items()})
        if first:
            for field in ("startup_ms", "data_load_ms", "main_to_first_result_ms"):
                row[field] = first.get(field)
            row["first_successful_query_summary_ms"] = first["total_query_ms"]
        process_rows.append(row)
        for marker in ("HSA_STATUS", "aborting with error", "AdaptiveCpp error report",
                       "hipMalloc() failed", "terminate called"):
            if marker in process.get("transcript_diagnostics", ""):
                diagnostics[marker] += 1

    write_json(target / "queries.json", query_rows)
    write_json(target / "comparisons.json", comparisons)
    write_json(target / "failures.json", failure_rows)
    write_json(target / "processes.json", process_rows)
    csv_file(target / "queries.csv", query_rows)
    csv_file(target / "comparisons.csv", [
        {**{k: row[k] for k in ("id", "scenario", "phase", "comparison", "metric", "after_faster", "after_slower")},
         "n_pairs": row["delta"]["n"], "delta_median_ms": row["delta"].get("median"),
         "delta_min_ms": row["delta"].get("min"), "delta_max_ms": row["delta"].get("max"),
         "percent_median": row["percent"].get("median")} for row in comparisons])
    csv_file(target / "failures.csv", failure_rows)
    csv_file(target / "processes.csv", process_rows)
    fraction_rows = [dict(scenario=scenario, reuse=reuse, component=component, percent=stats(values))
                     for (scenario, reuse, component), values in sorted(first_fractions.items())]
    write_json(target / "first-component-shares.json", fraction_rows)
    result = dict(processes=len(processes), attempts=sum(all_outcomes.values()), outcomes=dict(all_outcomes),
                  by_declared_status={k: dict(v) for k, v in status_outcomes.items()},
                  process_returncodes=dict(Counter(p["returncode"] for p in processes)),
                  timeouts=sum(p["timed_out"] for p in processes), crash_markers=dict(diagnostics),
                  query_statistics=len(query_rows), paired_statistics=len(comparisons),
                  summarizer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  repetitions="First: one call per process; repeat: median of all eight successful repeats per process; partial sequences excluded from paired estimates, never from failure counts.",
                  sign="delta = after - before; negative means faster. Seven paired blocks, no significance test or pseudoreplicated 56-sample claim.",
                  components="Shares are medians of individual observed fractions; not normalized sums of component medians. Execution includes possible device JIT and host/runtime work, not pure GPU kernel time.",
                  correctness="Oracle counts are separate from execution outcomes; missing oracle coverage is not a pass.")
    write_json(target / "report.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
