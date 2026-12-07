#!/usr/bin/env python3
"""Read-only, offline diagnosis of the frozen baseline; never launches a GPU."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
QUERIES = ("11", "12", "13", "21", "22", "23", "31", "32", "33", "34", "41", "42", "43")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def physical_bytes(data):
    records = [line.split("\t") for line in (data/"dataset.manifest").read_text().splitlines()]
    counts = {r[1]: int(r[2]) for r in records if r[0] == "table"}
    columns = []
    for r in records:
        if r[0] != "column":
            continue
        _, name, filename, kind, width = r
        table = re.match(r"[A-Z]+", filename)[0]
        n, width = counts[table], int(width)
        if kind == "FixedText":
            raw = np.memmap(data/filename, dtype="u1", mode="r", shape=(n, width))
            payload = 0
            for start in range(0, n, 1_000_000):
                zero = raw[start:start+1_000_000] == 0
                first = zero.argmax(axis=1)
                payload += int(np.where(zero.any(axis=1), first, width).sum(dtype=np.int64))
            offsets = (n+1)*(8 if n*width > 2**31-1 else 4)
            device = max(payload, 1)+offsets
            result_width = 16  # frozen ABI v2 TextView, not string payload copies
        else:
            payload, offsets, device, result_width = n*4, 0, n*4, 8
        columns.append(dict(name=name, filename=filename, table=table, rows=n, kind=kind, source_width=width,
                            device_bytes=device, payload_bytes=payload, offset_bytes=offsets,
                            result_value_bytes=result_width))
    return columns


def custom_expectations(data, columns):
    """Independent frozen-SQL predicates/reductions, never calls generated helpers."""
    definitions = {c["name"]: c for c in columns}

    def array(name):
        c = definitions[name]
        dtype = f"S{c['source_width']}" if c["kind"] == "FixedText" else "<i4"
        return np.memmap(data/c["filename"], dtype=dtype, mode="r")

    c_key, d_key = array("c_custkey"), array("d_datekey")
    if not np.array_equal(c_key, np.arange(1, len(c_key)+1)) or np.any(d_key[1:] <= d_key[:-1]):
        raise ValueError("Independent lookup requires consecutive customer PK and sorted unique date PK")
    c_segment = np.array([bytes(v).split(b"\0", 1)[0] for v in array("c_mktsegment")])
    c_region = np.array([bytes(v).split(b"\0", 1)[0] for v in array("c_region")])
    regions, region_ids = np.unique(c_region, return_inverse=True)
    year_values = array("d_year")
    fact = {name: array(name) for name in (
        "lo_custkey", "lo_orderdate", "lo_quantity", "lo_discount",
        "lo_tax", "lo_revenue", "lo_extendedprice")}
    years = np.unique(year_values)
    sums2, sums4 = np.zeros(len(years), dtype=np.int64), np.zeros(len(regions), dtype=np.int64)
    counts2, counts4 = np.zeros(len(years), dtype=np.int64), np.zeros(len(regions), dtype=np.int64)
    n = len(fact["lo_custkey"])
    for begin in range(0, n, 1_000_000):
        a = {name: values[begin:begin+1_000_000].astype(np.int64) for name, values in fact.items()}
        c = a["lo_custkey"]-1
        if c.min() < 0 or c.max() >= len(c_key):
            raise ValueError("Customer FK outside independent physical domain")
        d = np.searchsorted(d_key, a["lo_orderdate"])
        if np.any(d >= len(d_key)) or not np.array_equal(d_key[d], a["lo_orderdate"]):
            raise ValueError("Order-date FK has no independent dimension match")
        year = year_values[d]
        m2 = ((c_segment[c] == b"BUILDING") & (year == 1998)) | ((c_segment[c] == b"FURNITURE") & (year == 1997))
        m4 = ((a["lo_quantity"]*2 < a["lo_discount"]*10) |
              ((a["lo_tax"]+a["lo_discount"] >= 5) & (a["lo_tax"]+a["lo_discount"] <= 10)) |
              ((c_region[c] == b"ASIA") & (a["lo_revenue"] > 1_000_000)))
        # Bound reductions using Python integers before NumPy's Int64 operations.
        bound = max(int(np.abs(a["lo_revenue"]).max()),
                    int(np.abs(a["lo_extendedprice"]).max())*int(np.abs(a["lo_discount"]).max()))
        if bound*n > np.iinfo(np.int64).max:
            raise ValueError("Independent aggregate bound exceeds Int64")
        y = np.searchsorted(years, year[m2])
        np.add.at(sums2, y, a["lo_revenue"][m2])
        np.add.at(counts2, y, 1)
        r = region_ids[c[m4]]
        np.add.at(sums4, r, (a["lo_extendedprice"]*a["lo_discount"])[m4])
        np.add.at(counts4, r, 1)
    return dict(
        customer_america_dimension_rows=int(np.count_nonzero(c_region == b"AMERICA")),
        custom2=dict(input_rows=int(counts2.sum()), groups=int(np.count_nonzero(counts2)),
                     expected_rows=[[int(y), int(s)] for y, s, count in zip(years, sums2, counts2) if count]),
        custom4=dict(input_rows=int(counts4.sum()), groups=int(np.count_nonzero(counts4)),
                     expected_rows=[[bytes(r).decode(), int(s)] for r, s, count in zip(regions, sums4, counts4) if count]))


def size_value(text, scalars):
    """Fail closed: only the size operations present in these five plans."""
    if text.startswith("$"):
        return scalars[text[1:]]
    if text.isdecimal():
        return int(text)
    match = re.fullmatch(r"op(\d+)\((.*)\)", text)
    if not match:
        raise ValueError("Unsupported size expression: "+text)
    depth, split = 0, None
    for i, char in enumerate(match[2]):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and not depth:
            split = i
            break
    if split is None:
        raise ValueError("Missing expression separator")
    left = size_value(match[2][:split], scalars)
    right = size_value(match[2][split+1:], scalars)
    op = int(match[1])
    if op == 2:
        result = left+right
    elif op == 4:
        result = left*right
    elif op == 6:
        result = left//right+int(left % right != 0)
    elif op == 8:
        result = max(left, right)
    else:
        raise ValueError("Unsupported diagnostic size op: "+str(op))
    if result < 0 or result > 2**64-1:
        raise ValueError("Size exceeds UInt64")
    return result


def capacity(elements):
    return elements+elements//2 if elements <= 2**20 else elements


def allocation_model(plan, base, prefix_totals, budget):
    """First-query allocation ledger model, NOT measured memory or GPU execution."""
    sizes, allocations, scalars, events = {}, {"prepared-result": 8, "prepared-validity": 8}, {}, []
    prefix_totals = iter(prefix_totals)
    text_bytes, uploaded = 0, False

    def ensure(name, elements, width, line):
        old = allocations.get(name, 0)
        requested = elements*width
        if requested <= old:
            return
        new = capacity(elements)*width
        resident = base+sum(allocations.values())
        events.append(dict(line=line, allocation=name, previous_bytes=old, replacement_bytes=new,
                           required_bytes=resident+new, above_budget=resident+new > budget))
        allocations[name] = new

    for number, line in enumerate(plan.splitlines(), 1):
        fields = line.split("\t")
        if fields[0] == "text-parameter-bytes":
            text_bytes = int(fields[1])
        elif fields[0] == "buffer":
            sizes[fields[1]] = int(fields[3])
        elif fields[0] == "set":
            scalars[fields[1]] = size_value(fields[2], scalars)
        elif fields[0] == "ensure":
            # PcudaplanBackend stores scratch in DynamicDeviceBuffer<uint8_t>,
            # unlike scan/result buffers whose capacity unit is a typed element.
            ensure(fields[1], size_value(fields[2], scalars)*sizes[fields[1]], 1, number)
        elif fields[0] == "launch":
            if fields[3] == "1" and not uploaded:
                ensure("text-parameters", max(text_bytes, 1), 1, number)
                resident = base+sum(allocations.values())
                events.append(dict(line=number, allocation="pinned-text-upload", required_bytes=resident+text_bytes,
                                   above_budget=resident+text_bytes > budget))
                uploaded = True
        elif fields[0] == "prefix":
            if "prefix-overflow" not in allocations:
                allocations["prefix-overflow"] = 4  # constructor uses exact initial capacity
            count, scratch = size_value(fields[2], scalars), 0
            while count:
                count = (count+255)//256
                scratch += count
                if count == 1:
                    break
            ensure("prefix-scratch", scratch, 8, number)
            resident = base+sum(allocations.values())
            events.append(dict(line=number, allocation="pinned-prefix-read", required_bytes=resident+12,
                               above_budget=resident+12 > budget))
            scalars[fields[1]] = next(prefix_totals)
        elif fields[0] == "read":
            scalars[fields[1]] = 0  # hypothetical no-exhaustion continuation, not a GPU assertion
        elif fields[0] == "columns":
            rows = size_value(fields[1], scalars)
            for column, width in enumerate(fields[2:]):
                ensure("result-"+str(column), max(rows, 1), int(width), number)
                ensure("validity-"+str(column), max((rows+63)//64, 1), 8, number)
        else:
            raise ValueError("Unsupported allocation model operation: "+fields[0])
    if next(prefix_totals, None) is not None:
        raise ValueError("Unused independent prefix total")
    return dict(events=events, first_rejected=next((e for e in events if e["above_budget"]), None),
                hypothetical_peak_bytes=max([base, *[e["required_bytes"] for e in events]]),
                scope="Reconstructed first-query owner ledger, including grow-before-free and scan/staging. Continuation after rejection is hypothetical, not an observed peak.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=Path, required=True)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plans", type=Path, help="host-only dump_plan output directory")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/"analyzer.py").write_bytes(Path(__file__).read_bytes())
    series = args.series.resolve()
    aggregates = json.loads((series/"summary/queries.json").read_text())
    selected = {(r["id"], r["reuse"], r["phase"]): r for r in aggregates
                if r["scenario"] == "isolated" and not r["traces"]}
    hashes, comparisons = {}, []
    for name in QUERIES:
        path = args.legacy/(name+".txt")
        text = path.read_text()
        hashes[str(path.resolve())] = sha(path)
        times = [float(t) for t in re.findall(r"^Total time:\s*(\S+)\s*ms", text, re.M)]
        if len(times) != 4:
            raise ValueError("Expected first +three individual historical results: " + str(path))
        first = selected["q"+name+"--s0", False, "first"]
        warm_off = selected["q"+name+"--s0", False, "repeat"]
        warm_on = selected["q"+name+"--s0", True, "repeat"]
        comparisons.append(dict(
            query="q"+name, old_first_gpu_interval_ms=times[0], old_warm_individual_ms=times[1:],
            old_warm_median_ms=statistics.median(times[1:]),
            old_reported_mean=re.search(r"^Mean time:\s*(\S+)\s*ms", text, re.M)[1],
            new_summary_first_off_ms=first["total_query_ms_median"],
            new_generated_execute_first_off_ms=first["generated_execute_ms_median"],
            new_generated_execute_repeat_off_ms=warm_off["generated_execute_ms_median"],
            new_generated_execute_repeat_on_ms=warm_on["generated_execute_ms_median"],
            new_summary_first_off_range_ms=[first["total_query_ms_min"], first["total_query_ms_max"]],
            new_generated_execute_first_off_range_ms=[first["generated_execute_ms_min"], first["generated_execute_ms_max"]],
            new_generated_execute_repeat_on_range_ms=[warm_on["generated_execute_ms_min"], warm_on["generated_execute_ms_max"]],
            new_fetch_repeat_on_ms=warm_on["host_fetch_ms_median"],
            new_summary_repeat_on_ms=warm_on["total_query_ms_median"],
            new_modules_first_off=first["module_compiler_calls_range"]["median"],
            old_first_n=1, old_warm_n=3, new_processes=7, new_repeats_per_process=8))
    save(out/"historical-comparison.json", comparisons)
    with (out/"historical-comparison.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
        writer.writeheader()
        for r in comparisons:
            writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()})
    old = subprocess.run(["git", "show", "ac5e7b9:test/queries/example/q42.cpp"],
                         cwd=ROOT, capture_output=True, check=True)
    (out/"historical-q42.cpp").write_bytes(old.stdout)
    generated = {}
    for name in ("having_01_sum_threshold", "alias_02_table_column_aliases"):
        directory = series/"processes"/("b00-isolated-off-plain-"+name+"--s0")
        modules = []
        for path in sorted((directory/"modules").rglob("*.cpp")):
            text = path.read_text()
            modules.append(dict(
                path=str(path.relative_to(ROOT)), sha256=sha(path),
                result_updates="atomicAggregate" in text or "atomic_add_" in text,
                writes_result_validity="atomic_set_valid_bit(d_result_validity" in text,
                reads_sum_validity_for_having="bitmap_valid_at(d_result_validity, base + 1)" in text and "having_pass" in text,
                excerpts=[line for line in text.splitlines()
                          if any(k in line for k in ("having_pass", "local_agg_", "d_result[out +",
                                                     "atomic_set_valid_bit(d_result_validity", "aggregate_group_count"))]))
        generated[name] = modules
    save(out/"having-source-evidence.json", generated)
    columns = physical_bytes(args.data.resolve())
    base = sum(c["device_bytes"] for c in columns)
    wide_counts = json.loads((series/"oracle/report.json").read_text())["wide_counts"]
    wide = []
    for name, tables, count in (
        ("customer-star", ("LINEORDER", "CUSTOMER"), wide_counts["customer-region"]),
        ("customer-supplier-star", ("LINEORDER", "CUSTOMER", "SUPPLIER"), wide_counts["same-nation"])):
        selected_columns = [c for c in columns if c["table"] in tables]
        width = sum(c["result_value_bytes"] for c in selected_columns)
        wide.append(dict(
            name=name, rows=count, columns=len(selected_columns), value_bytes_per_row=width,
            one_full_gpu_result_value_bytes=count*width,
            duplicate_projection_and_output_value_bytes=2*count*width,
            lower_bound_current_full_resident_bytes=base+2*count*width,
            lower_bound_single_copy_resident_bytes=base+count*width,
            selected_input_columns_bytes=sum(c["device_bytes"] for c in selected_columns),
            note="Lower bound: excludes row IDs, counts/prefix, validity, scans, resize overlap, runtime and desktop. Not an observed peak or performance measurement."))
    save(out/"memory-lower-bounds.json", dict(base_device_column_bytes=base, columns=columns, wide=wide,
                                            memory_guard_budget_bytes=7715841639,
                                            nullable_scope="Native baseline has no validity sidecars; not a nullable-data memory estimate."))
    custom = custom_expectations(args.data.resolve(), columns)
    save(out/"custom-expectations.json", custom)
    if args.plans:
        counts = {c["table"]: c["rows"] for c in columns}
        n, customer, supplier, date = (counts[t] for t in ("LINEORDER", "CUSTOMER", "SUPPLIER", "DDATE"))
        america = custom["customer_america_dimension_rows"]
        totals = dict(
            custom2=[customer, n, date, n, custom["custom2"]["input_rows"], custom["custom2"]["groups"]],
            custom4=[customer, n, custom["custom4"]["input_rows"], custom["custom4"]["groups"]],
            proj_join_02_star_customer=[america, america, wide_counts["customer-region"]],
            stress_01_wide_star_customer=[america, america, wide_counts["customer-region"]],
            stress_02_wide_star_customer_supplier=[customer, n, supplier, wide_counts["same-nation"]])
        models = {}
        for name, values in totals.items():
            path = args.plans/(name+".plan.tsv")
            model = allocation_model(path.read_text(), base, values, 7715841639)
            process = series/"processes"/("b00-isolated-off-plain-"+name+"--s0")
            match = re.search(r"resident high-water requirement (\d+) bytes", (process/"stdout.txt").read_text())
            model.update(independent_prefix_totals=values, baseline_rejected_requirement_bytes=int(match[1]),
                         matches_recorded_rejection=model["first_rejected"]["required_bytes"] == int(match[1]),
                         plan_sha256=sha(path))
            (out/path.name).write_bytes(path.read_bytes())
            models[name] = model
        save(out/"allocation-models.json", models)
    for relative in (
        "src/core/visitor.cpp", "src/core/translator.cpp", "src/core/text_plan.cpp",
        "src/core/text_plan_join.cpp", "src/core/text_plan_group.cpp", "src/core/text_plan_sort.cpp",
        "src/core/text_plan_memory.cpp", "src/core/pcuda_runtime.cpp", "include/core/device_buffer.h"):
        hashes[relative] = sha(ROOT/relative)
    # Paths are explicitly serialized; no implicit changes to their inputs.
    save(out/"inputs.json", dict(argv={k: str(v.resolve()) if v is not None else None for k, v in vars(args).items()}, source_sha256=hashes,
                                scope="Offline diagnosis only. No engine/compiler/flags/cache/GPU execution changes."))
    print(json.dumps(dict(output=str(out), base_device_column_bytes=base, wide=wide), indent=2))


if __name__ == "__main__":
    main()
