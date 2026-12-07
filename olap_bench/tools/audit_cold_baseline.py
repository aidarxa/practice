#!/usr/bin/env python3
"""Post-collection preservation and independent, exact-integer manifest audit.

This is not a SQL implementation: expected results describe this frozen corpus.
No GPU/device helpers, performance timers or changes to raw measurements.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

import cold_baseline as baseline

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "test/pcuda_stage7_text"))
from validate_manifest import PhysicalOracle


def group_add(target, keys, values, mask=None):
    if mask is not None:
        keys, values = keys[mask], values[mask]
    np.add.at(target, keys, values)


def physical_expectations(physical):
    a = physical.arrays
    n = len(a["lo_orderkey"])
    if not n:
        raise ValueError("This audit requires a nonempty native dataset")
    for table, key in (("customer", "c_custkey"), ("supplier", "s_suppkey"), ("part", "p_partkey")):
        if not np.array_equal(a[key], np.arange(1, len(a[key])+1)):
            raise ValueError("Independent audit requires verified consecutive dimension keys: " + table)
    date_keys = a["d_datekey"]
    if len(np.unique(date_keys)) != len(date_keys):
        raise ValueError("Duplicate physical date key")
    first, last = int(date_keys.min()), int(date_keys.max())
    if last-first > 1_000_000:
        raise ValueError("Dense date lookup would exceed this audit's independent bound")
    date_rows = np.full(last-first+1, -1, dtype=np.int64)
    date_rows[date_keys-first] = np.arange(len(date_keys))
    years = np.unique(a["d_year"])
    if len(years) > 100:
        raise ValueError("Unexpected native year domain")
    date_year = np.searchsorted(years, a["d_year"])

    def dates(values):
        positions = values.astype(np.int64)-first
        inside = (positions >= 0) & (positions < len(date_rows))
        rows = np.full(len(values), -1, dtype=np.int64)
        rows[inside] = date_rows[positions[inside]]
        return rows

    nations = np.union1d(np.unique(a["c_nation"]), np.unique(a["s_nation"]))
    c_nation, s_nation = np.searchsorted(nations, a["c_nation"]), np.searchsorted(nations, a["s_nation"])
    seen_customers = np.zeros(len(a["c_custkey"]), dtype=bool)
    groups = {name: np.zeros(size, dtype=np.int64) for name, size in (
        ("year", len(years)), ("year_count", len(years)), ("low", len(years)), ("discount1", len(years)),
        ("or_count", len(years)), ("or_sum", len(years)), ("bucket", 3), ("bucket_count", 3),
        ("nation_pair", len(nations)**2), ("nation_pair_count", len(nations)**2),
        ("custom3", len(nations)), ("custom3_count", len(nations)))}
    counts = Counter()
    sums = Counter()
    minimum, maximum = None, None
    for begin in range(0, n, 1_000_000):
        end = min(begin+1_000_000, n)
        column = lambda name: a[name][begin:end].astype(np.int64)
        revenue, cost = column("lo_revenue"), column("lo_supplycost")
        quantity, discount = column("lo_quantity"), column("lo_discount")
        extended = column("lo_extendedprice")
        # Check a conservative accumulator bound before each integer reduction.
        bound = max(int(np.abs(revenue).max()), int(np.abs(cost).max()),
                    int(np.abs(extended).max()) * int(np.abs(discount).max()))
        if bound * n * 2 > np.iinfo(np.int64).max:
            raise ValueError("Independent exact Int64 accumulator bound exceeded")
        minimum = min(minimum, int(revenue.min())) if minimum is not None else int(revenue.min())
        maximum = max(maximum, int(revenue.max())) if maximum is not None else int(revenue.max())
        sums["revenue"] += int(revenue.sum(dtype=np.int64))
        sums["profit"] += int((revenue-cost).sum(dtype=np.int64))
        sums["extended_discount"] += int((extended*discount).sum(dtype=np.int64))
        predicates = {
            "filter_01_eq": quantity == 25,
            "filter_02_range": (quantity >= 25) & (quantity <= 35),
            "filter_03_or": (discount == 1) | (discount == 2),
            "filter_04_arithmetic": quantity*2 < discount*10,
            "filter_06_complex_boolean": ((quantity >= 10) & (quantity <= 20)) | ((discount >= 2) & (discount <= 4)),
        }
        counts.update({key: int(np.count_nonzero(mask)) for key, mask in predicates.items()})
        c, s, p = column("lo_custkey")-1, column("lo_suppkey")-1, column("lo_partkey")-1
        for indices, length in ((c, len(c_nation)), (s, len(s_nation)), (p, len(a["p_partkey"]))):
            if indices.min() < 0 or indices.max() >= length:
                raise ValueError("Independent physical foreign key is outside its table")
        seen_customers[c] = True
        customer = a["c_region"][c] == b"AMERICA"
        supplier = a["s_region"][s] == b"AMERICA"
        part = a["p_category"][p] == b"MFGR#12"
        order, commit = dates(a["lo_orderdate"][begin:end]), dates(a["lo_commitdate"][begin:end])
        if np.any(order < 0):
            raise ValueError("Native order date has no independent dimension match")
        year = date_year[order]
        counts.update({
            "join_01_customer_filter": int(np.count_nonzero(customer)),
            "join_02_supplier_filter": int(np.count_nonzero(supplier)),
            "join_03_part_filter": int(np.count_nonzero(part)),
            "join_04_date_filter": int(np.count_nonzero(years[year] == 1997)),
            "join_05_four_table_count": int(np.count_nonzero(part & supplier)),
            "custom5": int(np.count_nonzero((quantity >= a["p_size"][p].astype(np.int64)-5) &
                                           (quantity <= a["p_size"][p].astype(np.int64)+5))),
        })
        group_add(groups["year"], year, revenue)
        group_add(groups["year_count"], year, np.ones(len(year), dtype=np.int64))
        group_add(groups["low"], year, revenue, quantity < 25)
        group_add(groups["discount1"], year, revenue, discount == 1)
        group_add(groups["bucket"], np.where(quantity < 10, 0, np.where(quantity < 25, 1, 2)), revenue)
        group_add(groups["bucket_count"], np.where(quantity < 10, 0, np.where(quantity < 25, 1, 2)),
                  np.ones(len(year), dtype=np.int64))
        group_add(groups["or_count"], year, np.ones(len(year), dtype=np.int64))
        group_add(groups["or_sum"], year, revenue)
        extra = (commit >= 0) & (commit != order)
        group_add(groups["or_count"], date_year[commit[extra]], np.ones(int(extra.sum()), dtype=np.int64))
        group_add(groups["or_sum"], date_year[commit[extra]], revenue[extra])
        pair = c_nation[c]*len(nations)+s_nation[s]
        group_add(groups["nation_pair"], pair, revenue, customer & supplier)
        group_add(groups["nation_pair_count"], pair, np.ones(len(pair), dtype=np.int64), customer & supplier)
        same = (c_nation[c] == s_nation[s]) & customer
        group_add(groups["custom3"], c_nation[c], revenue, same)
        group_add(groups["custom3_count"], c_nation[c], np.ones(len(pair), dtype=np.int64), same)

    expected = {key: dict(rows=[[value]], ordered=False) for key, value in counts.items()}
    scalar = dict(
        agg_01_count_star=[n], agg_02_count_expr=[n], agg_03_sum_min_max=[sums["revenue"], minimum, maximum],
        agg_04_avg=[sums["revenue"]/n],
        agg_05_all_basic_aggs=[n, n, sums["revenue"], minimum, maximum, sums["revenue"]/n],
        agg_06_aggregate_expression=[sums["extended_discount"], sums["profit"]/n],
        nullable_agg=[n, n, sums["revenue"], sums["revenue"]/n], nullable_where=[0],
        filter_05_not_is_null=[n], three_valued_logic__s0=[n],
        distinct_02_count_distinct=[int(np.count_nonzero(seen_customers))],
        types_01_decimal_avg=[sums["extended_discount"]/100/n])
    expected.update({key: dict(rows=[value], ordered=False) for key, value in scalar.items()})
    yearly = [[int(year), int(total)] for year, total, present in
              zip(years, groups["year"], groups["year_count"]) if present]
    ranked = sorted(yearly, key=lambda row: -row[1])
    expected.update({
        "group_01_year_sum": dict(rows=yearly, ordered=False),
        "topn_01_order_by_sum_desc_limit": dict(rows=ranked[:5], ordered=True),
        "having_01_sum_threshold": dict(rows=[row for row in yearly if row[1] > 1_000_000_000_000], ordered=False),
        "alias_02_table_column_aliases": dict(rows=[row for row in ranked if row[1] > 1_000_000_000_000][:5], ordered=True),
        "mht_02_or_join_dedup": dict(rows=[[int(y), int(v)] for y, v in zip(years, groups["or_count"]) if v], ordered=False),
        "custom1": dict(rows=[[int(y), int(v)] for y, v, present in
                             zip(years, groups["or_sum"], groups["or_count"]) if present and 1992 <= y <= 1997], ordered=False),
        "distinct_01_single_column": dict(rows=[[int(y)] for y in years], ordered=False),
        "case_01_bucketed_sum": dict(rows=sorted([[i, int(v)] for i, v in enumerate(groups["bucket"])
                                                if groups["bucket_count"][i]], key=lambda row: -row[1]), ordered=True),
        "case_02_conditional_sum": dict(rows=sorted([[int(y), int(lo), int(di)] for y, lo, di in
                                                   zip(years, groups["low"], groups["discount1"])
                                                   if groups["year_count"][np.searchsorted(years, y)]], key=lambda row: -row[1])[:5], ordered=True),
        "custom3": dict(rows=[[bytes(nations[i]).decode(), int(v)] for i, v in enumerate(groups["custom3"])
                              if groups["custom3_count"][i]], ordered=False),
        "group_03_customer_nation_supplier_nation": dict(rows=[
            [bytes(nations[i//len(nations)]).decode(), bytes(nations[i%len(nations)]).decode(), int(v)]
            for i, v in enumerate(groups["nation_pair"]) if groups["nation_pair_count"][i]], ordered=False),
    })
    if minimum <= 0:
        raise ValueError("Constant visible 3VL checks require independently positive, non-NULL revenue")
    constants = {"proj_04_boolean_expr": 0, "nullable_is_null": 0,
                 "three_valued_logic__s1": 1, "three_valued_logic__s2": 0}
    return expected, constants, n


def compare(record, wanted):
    if record["row_count"] != len(wanted["rows"]) or len(record["rows"]) != len(wanted["rows"]):
        return "Independent complete result row-count mismatch"
    actual, expected = record["rows"], wanted["rows"]
    if not wanted["ordered"]:
        actual, expected = sorted(map(tuple, actual)), sorted(map(tuple, expected))
    for left, right in zip(actual, expected):
        if len(left) != len(right):
            return "Independent result width mismatch"
        for cell, value in zip(left, right):
            if isinstance(value, float):
                if not isinstance(cell, float) or not math.isclose(cell, value, rel_tol=1e-11, abs_tol=1e-7):
                    return "Independent Float64 result mismatch"
            elif type(cell) is not type(value) or cell != value:
                return "Independent exact integer/Text result mismatch"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=Path, required=True)
    args = parser.parse_args()
    out = args.series.resolve()
    if not (out / "collection-complete.json").exists():
        raise ValueError("Do not audit while measured GPU processes are active")
    target = out / "audit"
    target.mkdir(exist_ok=False)
    baseline.write_json(target / "command.json", dict(argv=sys.argv, script_sha256=baseline.sha(Path(__file__))))
    (target / "auditor.py").write_bytes(Path(__file__).read_bytes())
    series = json.loads((out / "series.json").read_text())
    baseline.ensure_pristine_inputs(series)
    paths = sorted((out / "processes").glob("*/process.json"),
                   key=lambda p: json.loads(p.read_text())["index"])
    schedule = list(baseline.process_specs(series["cases"], series["sessions"]))
    if len(paths) != len(schedule):
        raise ValueError("Raw processes differ from the frozen schedule")
    crash_markers = Counter()
    for index, (path, spec) in enumerate(zip(paths, schedule)):
        process = json.loads(path.read_text())
        block, scenario, reuse, traces, cases = spec
        items, stdin = baseline.workload(cases, series["trials"], series["limit"])
        if (process["index"], process["block"], process["scenario"], process["reuse"], process["traces"],
                process["items"], process["timed_out"]) != (index, block, scenario, reuse, traces, items, False):
            raise ValueError("Raw process does not match the planned condition/trials")
        if (path.parent / "stdin.sql").read_text() != stdin:
            raise ValueError("Raw SQL differs from the frozen workload")
        stdout = (path.parent / "stdout.txt").read_text(errors="replace")
        if any(value is None for value in baseline.segments(stdout, len(items)).values()):
            raise ValueError("Missing or duplicate raw SQL boundary")
        for marker in ("HSA_STATUS", "aborting with error", "AdaptiveCpp error report", "hipMalloc() failed", "terminate called"):
            if marker in stdout:
                crash_markers[marker] += 1
    physical = PhysicalOracle(Path(series["data"]))
    expected, constants, count = physical_expectations(physical)
    reference = json.loads((out / "oracle/reference.json").read_text())
    expected["group_02_year_brand_sum_q21_shape"] = dict(
        rows=[[total, year, brand] for year, brand, total in reference["sql"]["q21"]], ordered=False)
    baseline.write_json(target / "expected.json", dict(complete=expected, constants=constants, physical_rows=count))
    checked, failed, unverified, refined = Counter(), Counter(), Counter(), Counter()
    repeats, warm_failures = 0, []
    with (out / "analysis/records.jsonl").open() as source, (target / "checks.jsonl").open("x") as sink:
        for line in source:
            row = json.loads(line)
            if row["outcome"] != "executed":
                reason = "memory-rejected" if "Insufficient GPU memory" in row.get("detail", "") else row["outcome"]
                refined[reason] += 1
                continue
            refined["executed"] += 1
            if row["trial"] > 0:
                repeats += 1
                if not row["zero_module_work"]:
                    warm_failures.append({key: row[key] for key in ("id", "process", "trial")})
            query = row["query_id"]
            if query == "three_valued_logic":
                query += "__s" + str(row["statement_index"])
            error = None
            if query in expected:
                error = compare(row, expected[query])
            elif query in constants:
                if row["row_count"] != count or len(row["rows"]) != min(count, series["limit"]) or any(
                        value != [constants[query]] for value in row["rows"]):
                    error = "Independent non-NULL Boolean projection/count mismatch"
            else:
                unverified[row["id"]] += 1
                continue
            checked[row["id"]] += 1
            if error:
                failed[row["id"]] += 1
            entry = {key: row[key] for key in ("id", "query_id", "process", "trial", "scenario", "reuse", "traces")}
            entry.update(success=error is None, error=error, actual_count=row["row_count"],
                         actual_sample=row["rows"][:10] if error else None)
            sink.write(json.dumps(entry, ensure_ascii=False) + "\n")
    # Freeze raw input hashes only after checking preservation. Derived analyses
    # are not rewritten; the manifest enables later offline rechecks.
    with (target / "raw-sha256.jsonl").open("x") as sink:
        for folder in ("inventory", "sql", "processes"):
            for path in sorted((out / folder).rglob("*")):
                if path.is_file():
                    sink.write(json.dumps(dict(path=str(path.relative_to(out)), sha256=baseline.sha(path)), ensure_ascii=False)+"\n")
    result = dict(complete=True, protected_input_hashes=len(series["protected_sha256"]),
                  protected_inputs_unchanged=True, raw_schedule_verified=len(paths), all_sql_markers_present=True,
                  crash_markers=dict(crash_markers), refined_execution_outcomes=dict(refined),
                  independently_checked=sum(checked.values()), independent_passes=sum(checked.values())-sum(failed.values()),
                  independent_failures=dict(failed), checked_per_statement=dict(checked),
                  remaining_without_this_additional_oracle=dict(unverified),
                  successful_immediate_repeats=repeats, immediate_repeats_with_module_work=warm_failures,
                  semantic_success=not failed,
                  scope="Additional offline scalar/filter/join/group/CASE/OR/Boolean and future DISTINCT checks; SSB/four wide forms remain covered only where executed by oracle/report.json. No complete verification of unordered wide outputs.",
                  float_tolerance=dict(relative=1e-11, absolute=1e-7),
                  history="Initial analysis/report.json classifies all CLI [ERROR] as sql-error. Memory subtype is refined here from raw text; measurements and initial analysis are unchanged.")
    baseline.write_json(target / "report.json", result)
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("checked_per_statement", "remaining_without_this_additional_oracle")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
