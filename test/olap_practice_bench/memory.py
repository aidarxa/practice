#!/usr/bin/env python3
"""Offline owner-byte calculation for the two identical rejected SELECT * queries."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess

import numpy as np
import run

QUERY_IDS = ("proj_join_02_star_customer", "stress_01_wide_star_customer")


def capacity(count):
    return count + count // 2 if count <= 2**20 else count


class Ledger:
    def __init__(self, base, budget):
        self.owners = {"base-columns": base, "prepared-result": 8, "prepared-validity": 8}
        self.budget = budget
        self.events = []

    def reserve(self, name, elements, width=1, initial=False):
        old = self.owners.get(name, 0)
        if elements * width <= old:
            return
        new = (elements if initial else capacity(elements)) * width
        required = sum(self.owners.values()) + new
        self.events.append(dict(allocation=name, old_bytes=old, new_bytes=new,
                                resident_before=sum(self.owners.values()), required_bytes=required,
                                exceeds_budget=required > self.budget))
        self.owners[name] = new

    def temporary(self, name, size):
        self.reserve(name, size, initial=True)
        del self.owners[name]

    def prefix(self, count):
        if "prefix-overflow" not in self.owners:
            self.reserve("prefix-overflow", 1, 4, initial=True)
        size = 0
        while count:
            count = (count + 255) // 256
            size += count
            if count == 1:
                break
        self.reserve("prefix-scratch", size, 8)
        self.temporary("pinned-prefix", 12)


def model(plan, base, budget, selected_customers, result_rows):
    previous = run.baseline.load("practice_memory_size", "test/olap_repair_analysis/analyze.py")
    ledger = Ledger(base, budget)
    widths, scalars = {}, {}
    text_bytes = 0
    uploaded = False
    scratch = set()
    result_widths = None
    for line in plan.splitlines():
        fields = line.split("\t")
        kind = fields[0]
        if kind == "text-parameter-bytes":
            text_bytes = int(fields[1])
        elif kind == "buffer":
            widths[fields[1]] = int(fields[3])
        elif kind == "set":
            scalars[fields[1]] = previous.size_value(fields[2], scalars)
        elif kind == "release":
            ledger.owners.pop(fields[1], None)
            scratch.discard(fields[1])
        elif kind == "ensure":
            name = fields[1]
            elements = previous.size_value(fields[2], scalars)
            # Scratch allocation units are bytes, not the declared scalar type.
            ledger.reserve(name, elements * widths[name])
            scratch.add(name)
        elif kind == "prefix":
            ledger.prefix(previous.size_value(fields[2], scalars))
            if fields[1].startswith(("text_rows_", "text_build_total_")):
                scalars[fields[1]] = selected_customers
            elif fields[1].startswith("text_join_rows_"):
                scalars[fields[1]] = result_rows
            else:
                raise ValueError("No independent prefix total for " + fields[1])
        elif kind == "launch":
            if fields[2] == "1" and not uploaded:
                ledger.reserve("text-parameters", max(text_bytes, 1))
                ledger.temporary("pinned-parameters", text_bytes)
                uploaded = True
        elif kind == "columns":
            rows = previous.size_value(fields[1], scalars)
            if rows != result_rows:
                raise ValueError("Unexpected projection result extent")
            result_widths = list(map(int, fields[2:]))
            for i, width in enumerate(result_widths):
                ledger.reserve(f"result-value-{i}", max(rows, 1), width)
                ledger.reserve(f"result-validity-{i}", max((rows + 63) // 64, 1), 8)
        else:
            raise ValueError("Unsupported memory-plan step: " + kind)
    if result_widths is None:
        raise ValueError("No full output column allocation")
    peak = max(ledger.events, key=lambda e: e["required_bytes"])
    execution_owners = dict(ledger.owners)
    for name in scratch:
        ledger.owners.pop(name, None)
    retained = sum(ledger.owners.values())
    output_values = result_rows * sum(result_widths)
    result_validity = sum(size for name, size in ledger.owners.items()
                          if name.startswith("result-validity-"))
    services = retained - base - output_values - result_validity
    breakdown = dict(
        base_columns=base, projection_values=output_values,
        projection_byte_validity=result_rows * len(result_widths),
        output_values=output_values, output_bitmap_capacity=result_validity,
        output_permutation=result_rows * 8, services_and_prepared_buffers=services)
    if sum(breakdown.values()) != peak["required_bytes"]:
        raise ValueError("This plan's peak differs from the supported two-copy projection")
    # Upper bound, not a byte-exact fetch trace: both growing byte buffers and
    # a pinned copy are conservatively allowed at once. All source Text widths <=25.
    scan_items, count = 0, result_rows
    while count:
        count = (count + 255) // 256
        scan_items += count
        if count == 1:
            break
    fetch_upper_bound = (retained + 8 + 2 * result_rows * 8 +
                         capacity(scan_items) * 8 + 3 * result_rows * 25 + 12)
    return dict(base_bytes=base, result_rows=result_rows, output_columns=len(result_widths),
                output_value_width_sum=sum(result_widths),
                one_output_values_bytes=result_rows * sum(result_widths),
                first_rejected=next(e for e in ledger.events if e["exceeds_budget"]),
                modeled_device_peak_bytes=peak["required_bytes"], peak_event=peak,
                device_peak_breakdown_bytes=breakdown,
                additional_to_loaded_base_bytes=peak["required_bytes"] - base,
                shortfall_to_budget_bytes=peak["required_bytes"] - budget,
                execution_end_owners=execution_owners, post_execution_retained_bytes=retained,
                full_fetch_guard_upper_bound_bytes=fetch_upper_bound,
                events=ledger.events)


def compile_inspector(build, out):
    cache = {}
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        if ":" in line and "=" in line and not line.startswith(("#", "//")):
            left, value = line.split("=", 1)
            cache[left.split(":")[0]] = value
    target = build / "CMakeFiles/db_cli.dir"
    objects = [target / "src/core" / (name + ".cpp.o")
               for name in ("translator", "query_template", "optimizer_rules", "visitor")]
    libraries = [build / "libphysical_execution.a", build / "libquery_values.a",
                 build / "bench/loader/libssb_storage.a", build / "libchecked_sizes.a"]
    source = Path(__file__).with_name("memory_plan.cpp")
    argv = [cache["CMAKE_CXX_COMPILER"], *shlex.split(cache.get("CMAKE_CXX_FLAGS", "")),
            "-std=c++17", "-O2", "-I" + str(run.ROOT / "include"),
            "-I" + str(run.ROOT / "deps/include"), str(source),
            *map(str, objects), *map(str, libraries), "-L" + str(run.ROOT / "deps/lib"),
            "-Wl,-rpath," + str(run.ROOT / "deps/lib"), "-lsqlparser",
            "-o", str(out / "memory_plan")]
    run.write(out / "compile-command.json", dict(argv=argv, input_sha256={
        str(p): run.digest(p) for p in [source, *objects, *libraries]}))
    temporary = out / "tmp"
    temporary.mkdir()
    with (out / "compile.stdout").open("wb") as stdout, (out / "compile.stderr").open("wb") as stderr:
        subprocess.run(argv, cwd=run.ROOT, stdout=stdout, stderr=stderr, check=True,
                       env=dict(os.environ, TMPDIR=str(temporary)))
    dependencies = subprocess.check_output(["ldd", str(out / "memory_plan")], text=True)
    (out / "ldd.txt").write_text(dependencies)
    if any(name in dependencies for name in ("libamdhip", "libacpp", "libsycl", "libhsa-runtime")):
        raise ValueError("The offline inspector unexpectedly links a GPU runtime")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evidence", type=Path,
                        help="New compact JSON file; existing files are never overwritten")
    args = parser.parse_args()
    series = args.series.resolve()
    frozen = json.loads((series / "series.json").read_text())
    run.baseline.ensure_pristine_inputs(frozen)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    compile_inspector(Path(frozen["build"]), out)
    (out / "memory.py").write_bytes(Path(__file__).read_bytes())
    (out / "memory_plan.cpp").write_bytes(Path(__file__).with_name("memory_plan.cpp").read_bytes())
    data = Path(frozen["data"])
    if list(data.glob("*.null*")):
        raise ValueError("This calculation is limited to the frozen nonnullable native dataset")
    previous = run.baseline.load("practice_memory_physical", "test/olap_repair_analysis/analyze.py")
    columns = previous.physical_bytes(data)
    base = sum(c["device_bytes"] for c in columns)
    arrays = {c["name"]: np.memmap(data / c["filename"],
              dtype=f"S{c['source_width']}" if c["kind"] == "FixedText" else "<i4", mode="r")
              for c in columns if c["name"] in ("c_custkey", "c_region", "lo_custkey")}
    if not np.array_equal(arrays["c_custkey"], np.arange(1, len(arrays["c_custkey"]) + 1)):
        raise ValueError("Consecutive unique customer PKs not proved")
    america = arrays["c_region"] == b"AMERICA"
    selected_customers, n = int(np.count_nonzero(america)), len(arrays["lo_custkey"])
    result_rows = 0
    for begin in range(0, n, 1_000_000):
        key = arrays["lo_custkey"][begin:begin + 1_000_000]
        if key.min() < 1 or key.max() > len(america):
            raise ValueError("Invalid physical FK")
        result_rows += int(np.count_nonzero(america[key - 1]))
    records = [json.loads(line) for line in (series / "analysis/records.jsonl").read_text().splitlines()]
    failed = [r for r in records if r["outcome"] == "memory-rejected"]
    if len(failed) != 10 or any(sum(r["query_id"] == identity for r in failed) != 5
                               for identity in QUERY_IDS):
        raise ValueError("Expected five saved refusals for each of the two supported queries")
    messages = [tuple(map(int, re.search(r"requirement (\d+) bytes.*budget (\d+) bytes",
                " ".join(r["errors"])).groups())) for r in failed]
    if len(set(messages)) != 1:
        raise ValueError("Not all observed memory refusals have the same requirement")
    first, budget = messages[0]
    calculated = []
    for identity in QUERY_IDS:
        case = next(c for c in frozen["cases"] if c["query_id"] == identity)
        path = out / (identity + ".plan.tsv")
        argv = [str(out / "memory_plan"), str(data), str(series / "sql" / case["path"])]
        run.write(out / (identity + ".command.json"), dict(argv=argv))
        with path.open("wb") as stdout, (out / (identity + ".stderr")).open("wb") as stderr:
            subprocess.run(argv, stdout=stdout, stderr=stderr, check=True)
        estimate = model(path.read_text(), base, budget, selected_customers, result_rows)
        if estimate["first_rejected"]["required_bytes"] != first:
            raise ValueError("Reconstructed first refusal does not match the observed byte count")
        if estimate["full_fetch_guard_upper_bound_bytes"] >= estimate["modeled_device_peak_bytes"]:
            raise ValueError("Fetch might exceed the modeled execution peak; refine its bound")
        estimate["query_id"] = identity
        estimate["plan_sha256"] = run.digest(path)
        # Conservative upward rounding, not an exact integer minimum of the guard.
        # The fixed 512 MiB reserve is smaller than 10% at this capacity.
        estimate["total_with_10pct_reserve_bytes"] = (estimate["modeled_device_peak_bytes"] * 10 + 8) // 9
        calculated.append(estimate)
    result = dict(scope="Offline continuation of current owner allocations, not a measured hardware peak. "
                  "No SQL execution, GPU launches, or policy changes. CPU QueryResult RAM and hidden runtime "
                  "allocations are not included.", selected_customers=selected_customers,
                  observed_first_requirement_bytes=first, observed_budget_bytes=budget,
                  calculations=calculated, source_columns=columns)
    run.baseline.ensure_pristine_inputs(frozen)
    run.write(out / "memory.json", result)
    compact = dict(
        source_directory=str(out.relative_to(run.ROOT)), protected_inputs_verified=len(frozen["protected_sha256"]),
        source_sha256={str(Path(__file__).relative_to(run.ROOT)): run.digest(Path(__file__)),
                       "test/olap_practice_bench/memory_plan.cpp":
                       run.digest(Path(__file__).with_name("memory_plan.cpp"))},
        memory_json_sha256=run.digest(out / "memory.json"),
        scope=result["scope"], selected_customers=selected_customers,
        observed_first_requirement_bytes=first, observed_budget_bytes=budget,
        calculations=[{k: c[k] for k in (
            "query_id", "result_rows", "output_columns", "base_bytes", "one_output_values_bytes",
            "modeled_device_peak_bytes", "full_fetch_guard_upper_bound_bytes",
            "additional_to_loaded_base_bytes", "shortfall_to_budget_bytes",
            "total_with_10pct_reserve_bytes", "device_peak_breakdown_bytes",
            "first_rejected", "peak_event", "plan_sha256")} for c in calculated])
    if args.evidence:
        with args.evidence.open("x") as stream:
            stream.write(json.dumps(compact, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
