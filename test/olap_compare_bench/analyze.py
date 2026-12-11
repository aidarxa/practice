#!/usr/bin/env python3
"""Offline bounded-memory native transcript extraction; never execute benchmark SQL."""
import argparse
from array import array
from collections import Counter
from contextlib import contextmanager
import csv
from decimal import Decimal
import hashlib
import heapq
import gzip
import io
import json
import math
import mmap
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

import run
import continuation

BOUNDARY = run.PREFIX.encode()
DUCK_TIME = re.compile(rb"Run Time \(s\): real ([0-9.]+) user ([0-9.]+) sys ([0-9.]+)")
CH_TIME = re.compile(r"(?m)^([0-9]+(?:\.[0-9]+)?)\r?$")
BLOCK = 8 * 1024**2


def kind_error(text):
    if re.search(r"MEMORY_LIMIT_EXCEEDED|Out of Memory|cannot allocate|memory limit|bad_alloc", text, re.I):
        return "memory-error"
    if re.search(r"TIMEOUT|time.limit|time.limit.exceeded", text, re.I):
        return "timeout"
    return "sql-error"


def normalize_deadline_records(records):
    """A printed prefix is not a successful result when the native deadline fired."""
    normalized = []
    previous_ok = True
    for source in records:
        record = dict(source)
        if record.get("deadline_fired") and record["outcome"] == "executed":
            record.update(outcome_before_deadline_fix="executed", outcome="timeout",
                          partial_output=True)
        if record["phase"].startswith("hot") and not previous_ok:
            record["temperature_status"] = "repeat-after-error"
        previous_ok = previous_ok and record["outcome"] == "executed"
        normalized.append(record)
    return normalized


def tsv_cell(value):
    if value == "\\N":
        return None
    table = {"0": "\0", "a": "\a", "b": "\b", "f": "\f", "n": "\n", "r": "\r",
             "t": "\t", "v": "\v", "\\": "\\"}
    return re.sub(r"\\(.)", lambda m: table.get(m[1], m[1]), value)


def typed_cell(value, kind):
    if value is None:
        return None
    if kind == "text":
        return value
    if kind == "boolean":
        if value.lower() in ("true", "1"):
            return True
        if value.lower() in ("false", "0"):
            return False
        raise ValueError("Invalid native Boolean: " + repr(value))
    return float(value) if kind == "float" else int(value)


def parsed_rows(path, engine, types):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        if engine == "duckdb":
            reader = csv.reader(stream)
            next(reader)
            for row in reader:
                if len(row) != len(types):
                    raise ValueError("CSV result width changed")
                yield [typed_cell(None if v == "\\N" else v, kind) for v, kind in zip(row, types)]
        else:
            next(stream)
            for line in stream:
                values = [tsv_cell(v) for v in line.removesuffix("\n").split("\t")]
                if len(values) != len(types):
                    raise ValueError("TSV result width changed")
                yield [typed_cell(v, kind) for v, kind in zip(values, types)]


def header(raw, engine):
    text = raw.decode("utf-8").removesuffix("\n")
    return next(csv.reader([text])) if engine == "duckdb" else [tsv_cell(v) for v in text.split("\t")]


def region(mm, begin, end, target=None):
    digest, rows = hashlib.sha256(), 0
    sink = gzip.open(target, "xb", compresslevel=1) if target is not None else None
    try:
        for offset in range(begin, end, BLOCK):
            block = mm[offset:min(offset + BLOCK, end)]
            digest.update(block)
            rows += block.count(b"\n")
            if sink is not None:
                sink.write(block)
    finally:
        if sink is not None:
            sink.close()
    return digest.hexdigest(), max(0, rows - 1)


@contextmanager
def transcript(directory):
    source = directory / "stdout.log"
    if source.exists():
        with source.open("rb") as stream:
            yield stream
    else:
        # Only one completed transcript is expanded at once, after all measurements.
        with tempfile.TemporaryFile(dir=directory) as stream, gzip.open(directory / "stdout.log.gz", "rb") as archive:
            while block := archive.read(BLOCK):
                stream.write(block)
            stream.flush()
            stream.seek(0)
            yield stream


def repeated_region(mm, begin, end, unit, count):
    if end - begin != len(unit) * count:
        return False
    batch = max(1, BLOCK // len(unit))
    expected = unit * batch
    while count >= batch:
        if mm[begin:begin + len(expected)] != expected:
            return False
        begin += len(expected)
        count -= batch
    return mm[begin:end] == unit * count


def boolean_unit(data, begin, value, engine):
    word = (b"true" if value else b"false") if engine == "duckdb" else (b"1" if value else b"0")
    ending = b"\r\n" if data[begin + len(word):begin + len(word) + 2] == b"\r\n" else b"\n"
    return word + ending


def canonical_integer_block(block, engine):
    # Only integer fields use this path: CR cannot be part of a numeric value.
    return block.replace(b"\r", b"").replace(b",", b"\t") if engine == "duckdb" else block


def extract(out, process, positive_revenue, source_rows):
    directory = out / process["directory"]
    engine, variant, items = process["engine"], process["variant"], process["items"]
    stderr = (directory / "stderr.log").read_text(errors="replace")
    times = list(CH_TIME.finditer(stderr)) if engine == "clickhouse" else []
    events = {}
    if (directory / "query-log.jsonl").is_file():
        for line in (directory / "query-log.jsonl").read_text().splitlines():
            event = json.loads(line)
            found = re.search(re.escape(run.PREFIX) + r"(\d+)__", event.get("query", ""))
            if found and event["type"] != "QueryStart":
                events[int(found[1])] = event
    answer_dir = out / "answers" / engine / variant
    answer_dir.mkdir(parents=True, exist_ok=True)
    records = []
    with transcript(directory) as stream:
        if stream.seek(0, 2) == 0:
            bounds, mm = [], None
        else:
            mm = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
            pattern = (rb"(?m)^/\* " + re.escape(BOUNDARY) + rb"(\d+)__ \*/\r?\n" if engine == "clickhouse"
                       else rb"(?m)^" + re.escape(BOUNDARY) + rb"(\d+)__\r?\n")
            bounds = list(re.finditer(pattern, mm))
        try:
            blocks = {int(bound[1]): (bound.end(), bounds[n + 1].start() if n + 1 < len(bounds) else len(mm))
                      for n, bound in enumerate(bounds)}
            for index, item in enumerate(items):
                case = item["case"]
                record = dict(engine=engine, variant=variant, id=case["id"], query_id=case["query_id"],
                              statement_index=case["statement_index"], class_id=case["class_id"],
                              phase=item["phase"], trial=item["trial"], position=index + 1,
                              process=process["index"], process_tag=process["tag"],
                              outcome="not-executed", timing_ms=None, native_seconds=None,
                              native_unit="s", native_metric="clickhouse-client --time" if engine == "clickhouse"
                               else "DuckDB .timer Run Time (s): real", module_counters="no data")
                record["resident_ready"] = process.get("resident_ready", False)
                record["preload_profile"] = process.get("preload_profile", continuation.profile(engine))
                record["deadline_fired"] = (directory / ("watchdog-" + str(index) + ".fired")).exists()
                if index not in blocks:
                    if process.get("preload_error"):
                        record["outcome"] = "preload-error"
                    records.append(record)
                    continue
                begin, end = blocks[index]
                errors = ""
                if engine == "clickhouse":
                    echo_end = mm.find(b";\n", begin, end)
                    if echo_end < 0:
                        record["outcome"] = "incomplete-echo"
                        records.append(record)
                        continue
                    begin = echo_end + 2
                    if index < len(times):
                        record["native_seconds"] = times[index][1]
                        record["native_timer_text"] = times[index][0].strip()
                        error_end = times[index + 1].start() if index + 1 < len(times) else len(stderr)
                        errors = stderr[times[index].end():error_end].strip()
                    event = events.get(index)
                    if event:
                        record["server_event"] = {k: v for k, v in event.items() if k != "query"}
                        if int(event["exception_code"]):
                            errors = errors or "ClickHouse exception code " + str(event["exception_code"])
                else:
                    timer = mm.rfind(b"Run Time (s): real ", begin, end)
                    if timer >= 0:
                        parsed = DUCK_TIME.match(mm, timer, end)
                        if parsed:
                            record["native_seconds"] = parsed[1].decode()
                            record["native_timer_text"] = parsed[0].decode()
                            record["native_user_seconds"], record["native_sys_seconds"] = parsed[2].decode(), parsed[3].decode()
                            end = timer
                if record["native_seconds"] is not None:
                    record["timing_ms"] = float(Decimal(record["native_seconds"]) * 1000)
                    record["rounded_to_zero"] = Decimal(record["native_seconds"]) == 0
                # Echo may be followed by a blank separator, never strip payload Text.
                while begin < end and mm[begin:begin + 1] == b"\n":
                    begin += 1
                has_result = begin < end
                if errors or not has_result or record["deadline_fired"]:
                    errors = errors or stderr
                    record.update(outcome="timeout" if record["deadline_fired"] else
                                  kind_error(errors) if errors else "missing-result", errors=errors[:12000])
                    if record["deadline_fired"]:
                        record["partial_output"] = has_result
                    if process["timed_out"] and record["native_seconds"] is None:
                        record["outcome"] = "timeout"
                elif record["timing_ms"] is None:
                    record["outcome"] = "timeout" if process["timed_out"] else "missing-native-timer"
                else:
                    line_end = mm.find(b"\n", begin, end)
                    columns = header(mm[begin:line_end + 1], engine)
                    if len(columns) != len(case["result_types"]):
                        record.update(outcome="invalid-result-width", columns=columns)
                    else:
                        target = answer_dir / (case["id"] + (".csv.gz" if engine == "duckdb" else ".tsv.gz"))
                        save = not target.exists() and item["phase"] != "session-first"
                        checksum, count = region(mm, begin, end, target if save else None)
                        record.update(outcome="executed", columns=columns, row_count=count,
                                      body_bytes=end - begin, answer_sha256=checksum)
                        if case["result_types"] == ["boolean"] and positive_revenue:
                            value = case["query_id"] == "three_valued_logic" and case["statement_index"] == 1
                            unit = boolean_unit(mm, line_end + 1, value, engine)
                            exact = repeated_region(mm, line_end + 1, end, unit, source_rows)
                            record["independent_correctness"] = "oracle-pass" if exact else "oracle-fail"
                            record["complete_boolean_expected"] = value
                        if save:
                            run.write(target.with_suffix(target.suffix + ".json"),
                                      dict(engine=engine, variant=variant, id=case["id"], columns=columns,
                                           types=case["result_types"], row_count=count, sha256=checksum,
                                           source_process=process["directory"], source_phase=item["phase"],
                                           source_begin=begin, source_end=end, full_answer=True))
                        if end - begin < 2 * 1024**2:
                            # A tiny temporary range, not a fifth SQL execution.
                            temporary = out / "spool"
                            temporary.mkdir(exist_ok=True)
                            small = temporary / "small.tmp"
                            small.write_bytes(mm[begin:end])
                            record["rows"] = list(parsed_rows(small, engine, case["result_types"]))
                            small.unlink()
                records.append(record)
        finally:
            if mm is not None:
                mm.close()
    previous_ok = True
    for record in records:
        if record["phase"].startswith("hot") and not previous_ok:
            record["temperature_status"] = "repeat-after-error"
        else:
            record["temperature_status"] = record["phase"]
        previous_ok = previous_ok and record["outcome"] == "executed"
    return records


GROUPS = {
    "q11": [], "q12": [], "q13": [], "q21": ["d_year", "p_brand1"], "q22": ["d_year", "p_brand1"],
    "q23": ["d_year", "p_brand1"], "q31": ["d_year", "c_nation", "s_nation"],
    "q32": ["d_year", "c_city", "s_city"], "q33": ["d_year", "c_city", "s_city"],
    "q34": ["d_year", "c_city", "s_city"], "q41": ["d_year", "c_nation"],
    "q42": ["d_year", "s_nation", "p_category"], "q43": ["d_year", "s_city", "p_brand1"],
}


def ssb_check(records, reference):
    for record in records:
        if record["query_id"] not in GROUPS or record["outcome"] != "executed":
            continue
        columns = record["columns"]
        indices = [columns.index(key) for key in GROUPS[record["query_id"]]]
        indices += [n for n in range(len(columns)) if n not in indices]
        actual = [tuple(row[n] for n in indices) for row in record["rows"]]
        expected = reference["sql"][record["query_id"]]
        record["independent_correctness"] = "oracle-pass" if Counter(actual) == Counter(map(tuple, expected)) else "oracle-fail"


def equal_small(left, right, ordered):
    def equal_row(a, b):
        if len(a) != len(b):
            return False
        return all(math.isclose(x, y, rel_tol=1e-11, abs_tol=1e-7) if isinstance(x, float) and isinstance(y, float)
                   else type(x) is type(y) and x == y for x, y in zip(a, b))
    if len(left) != len(right):
        return False
    if ordered:
        return all(equal_row(a, b) for a, b in zip(left, right))
    unused = list(right)
    for row in left:
        match = next((i for i, candidate in enumerate(unused) if equal_row(row, candidate)), None)
        if match is None:
            return False
        unused.pop(match)
    return True


def canonical_file(out, config, case, normalizer=None):
    engine, variant = config["engine"], config["variant"]
    answer = out / "answers" / engine / variant / (case["id"] + (".csv.gz" if engine == "duckdb" else ".tsv.gz"))
    if not answer.exists():
        return None
    target = out / "analysis" / "canonical" / engine / variant / (case["id"] + ".jsonl")
    target.parent.mkdir(parents=True, exist_ok=True)
    # Native sorting is offline; duplicate rows remain duplicate rows.
    ordered = bool(re.search(r"\border\s+by\b", case["sql_original"], re.I))
    if ordered:
        sink = target.open("xb")
        sort = None
    else:
        sink = target.open("xb")
        sort = subprocess.Popen(["sort", "-S", "1G", "--parallel=2", "-T", str(out / "analysis")],
                                stdin=subprocess.PIPE, stdout=sink, env=dict(run.os.environ, LC_ALL="C"))
    stream = sort.stdin if sort is not None else sink
    try:
        if normalizer is not None and "float" not in case["result_types"]:
            label = engine + "-" + variant + "-" + case["id"]
            errors_path = out / "analysis/tools" / (label + ".normalize.stderr")
            with errors_path.open("wb") as errors:
                archive = subprocess.Popen(["gzip", "-d", "-c", str(answer)], stdout=subprocess.PIPE, stderr=errors)
                try:
                    command = [normalizer, "csv" if engine == "duckdb" else "tsv",
                               ",".join(case["result_types"])]
                    converted = subprocess.run(command, stdin=archive.stdout, stdout=stream, stderr=errors)
                    archive.stdout.close()
                    archive_rc = archive.wait()
                finally:
                    if archive.poll() is None:
                        archive.kill()
                        archive.wait()
            run.write(errors_path.with_suffix(".json"), dict(
                argv=command, input_gzip=str(answer), normalizer_returncode=converted.returncode,
                gzip_returncode=archive_rc, exact=True))
            if converted.returncode or archive_rc:
                raise ValueError("Native full-payload normalization failed")
        elif all(kind == "integer" for kind in case["result_types"]):
            # Native integer formatters are canonical decimal; chunk conversion is exact.
            with gzip.open(answer, "rb") as source:
                source.readline()
                while block := source.read(BLOCK):
                    stream.write(canonical_integer_block(block, engine))
        else:
            for row in parsed_rows(answer, engine, case["result_types"]):
                stream.write((json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode())
    finally:
        stream.close()
        if sort is not None:
            rc = sort.wait()
            sink.close()
            if rc:
                raise ValueError("Offline sort failed")
    return target


def compare_answers(out, series, records, normalizer=None):
    frozen = {(c["engine"], c["variant"]): c for c in series["configs"]}
    selected_records = {}
    for record in records:
        key = (record["engine"], record["variant"], record["id"])
        if record["outcome"] == "executed" and record["phase"] != "session-first":
            selected_records.setdefault(key, record)
    comparisons = []
    for case in frozen[("clickhouse", "star")]["cases"]:
        identity = case["id"]
        options = [(engine, variant) for engine, variant in frozen if (engine, variant, identity) in selected_records]
        if not options:
            continue
        base_key = options[0]
        base = selected_records[(*base_key, identity)]
        base_path = None
        for candidate_key in options[1:]:
            candidate = selected_records[(*candidate_key, identity)]
            status, details = "agreement", ""
            if base["row_count"] != candidate["row_count"] or len(base["columns"]) != len(candidate["columns"]):
                status = "mismatch"
            elif "complete_boolean_expected" in base and "complete_boolean_expected" in candidate:
                status = "agreement" if base["independent_correctness"] == candidate["independent_correctness"] == "oracle-pass" else "mismatch"
            elif (base.get("oracle_method", "").startswith("complete-independent-") and
                  candidate.get("oracle_method", "").startswith("complete-independent-")):
                if base.get("independent_correctness") != "oracle-pass" or candidate.get("independent_correctness") != "oracle-pass":
                    status = "mismatch"
                details = "Both complete answers independently verified against the same source multiset or complete Boolean stream; no sorting required."
            elif "rows" in base and "rows" in candidate:
                if case["query_id"] == "topn_02_order_by_projection":
                    # Different rows tied at the LIMIT boundary are legitimate.
                    left = [r[1] for r in base["rows"]]
                    right = [r[1] for r in candidate["rows"]]
                    status = "agreement-with-ties" if left == right and base.get("independent_correctness") == candidate.get("independent_correctness") == "oracle-pass" else "mismatch"
                    details = "Full rows checked against source; any valid identities at equal-revenue SQL LIMIT boundary are accepted."
                elif not equal_small(base["rows"], candidate["rows"], bool(re.search(r"\border\s+by\b", case["sql_original"], re.I))):
                    status = "mismatch"
            else:
                if base_path is None:
                    base_case = next(c for c in frozen[base_key]["cases"] if c["id"] == identity)
                    base_path = canonical_file(out, frozen[base_key], base_case, normalizer)
                other_case = next(c for c in frozen[candidate_key]["cases"] if c["id"] == identity)
                other = canonical_file(out, frozen[candidate_key], other_case, normalizer)
                cmp = subprocess.run(["cmp", "-s", str(base_path), str(other)])
                if cmp.returncode > 1:
                    raise ValueError("Offline full-payload cmp failed")
                status = "agreement" if cmp.returncode == 0 else "mismatch"
            comparisons.append(dict(id=identity, base="/".join(base_key), candidate="/".join(candidate_key),
                                    status=status, details=details, complete_payload_compared=status in ("agreement", "agreement-with-ties")))
            print(f"Compared {identity}: {base_key} vs {candidate_key}: {status}", flush=True)
            if "other" in locals() and other is not None and other.exists():
                other.unlink()
                other = None
        if base_path is not None and base_path.exists():
            base_path.unlink()
    return comparisons


def tables(out, series, records, comparisons, validation_status=None):
    target = out / "analysis"
    compact = [{k: v for k, v in record.items() if k != "rows"} for record in records]
    with (target / "attempts.jsonl").open("x") as stream:
        for record in compact:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    fields = ["engine", "variant", "id", "query_id", "statement_index", "phase", "temperature_status",
              "position", "process", "outcome", "timing_ms", "native_seconds", "native_unit",
              "native_metric", "rounded_to_zero", "row_count", "independent_correctness",
              "resident_ready", "swap_observed", "deadline_fired", "preload_profile",
              "partial_output", "outcome_before_deadline_fix"]
    with (target / "attempts.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(compact)
    summary = []
    for config in series["configs"]:
        for case in config["cases"]:
            group = [r for r in records if r["engine"] == config["engine"] and
                     r["variant"] == config["variant"] and r["id"] == case["id"]]
            row = dict(engine=config["engine"], variant=config["variant"], id=case["id"],
                       native_metric=group[0]["native_metric"], native_unit="s", reported_unit="ms")
            for record in group:
                phase = record["phase"].replace("-", "_")
                row[phase + "_ms"] = record["timing_ms"] if record["outcome"] == "executed" else None
                row[phase + "_status"] = record["outcome"]
                row[phase + "_position"] = record["position"]
                row[phase + "_preload_profile"] = record.get("preload_profile")
            hot = [r for r in group if r["temperature_status"] in ("hot1", "hot2", "hot3") and r["outcome"] == "executed"]
            if len(hot) == 3:
                values = [r["timing_ms"] for r in hot]
                row.update(hot_median_ms=statistics.median(values), hot_min_ms=min(values), hot_max_ms=max(values))
            row["independent_correctness"] = ";".join(sorted({r.get("independent_correctness", "not-independently-checked") for r in group}))
            cohort = config["engine"] + "/" + config["variant"]
            row["cross_engine_correctness"] = ";".join(sorted({
                c["status"] for c in comparisons if c["id"] == case["id"] and
                cohort in (c["base"], c["candidate"])})) or "not-checked"
            if validation_status is not None:
                row["independent_correctness"] = validation_status
                row["cross_engine_correctness"] = validation_status
            summary.append(row)
    fields = list(dict.fromkeys(key for row in summary for key in row))
    with (target / "summary.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    run.write(target / "comparisons.json", comparisons)
    run.write(target / "summary.json", dict(
        attempts=len(records), outcomes=dict(Counter(r["outcome"] for r in records)),
        ssb=dict(Counter(r.get("independent_correctness", "not-checked") for r in records if r["query_id"] in GROUPS)),
        comparisons=dict(Counter(c["status"] for c in comparisons)),
        full_answers=len(list((out / "answers").rglob("*.csv.gz"))) + len(list((out / "answers").rglob("*.tsv.gz"))),
        table=summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    policy_path = out / "validation-policy.json"
    if policy_path.is_file() and json.loads(policy_path.read_text()).get("skip_result_validation") is True:
        import timing_only
        timing_only.prepare_summary(out)
        print("Result validation skipped by user request; exported existing native metadata only.")
        return
    if not (out / "collection-complete.json").is_file():
        raise ValueError("Refusing analysis before all measured engine processes finish")
    run.no_engines()
    (out / "analysis").mkdir(exist_ok=False)
    series = json.loads((out / "series.json").read_text())
    source_rows = json.loads((run.DATA / "completion.json").read_text())["row_counts"]["lineorder"]
    with (run.DATA / "native/LINEORDER12").open("rb") as source:
        revenues = array("i")
        revenues.fromfile(source, source_rows)
    if run.sys.byteorder != "little":
        revenues.byteswap()
    minimum = min(revenues)
    top = heapq.nlargest(100, revenues)
    with (run.DATA / "native/LINEORDER0").open("rb") as source:
        keys = array("i")
        keys.fromfile(source, source_rows)
    if run.sys.byteorder != "little":
        keys.byteswap()
    cutoff = top[-1]
    top_pairs = Counter((key, revenue) for key, revenue in zip(keys, revenues) if revenue >= cutoff)
    run.write(out / "analysis/physical-oracle.json", dict(
        rows=len(revenues), minimum_revenue=minimum, top_revenues=top,
        top_pairs=[[key, revenue, count] for (key, revenue), count in top_pairs.items()]))
    del keys, revenues
    records = []
    for path in sorted(out.glob("*/*/*/process.json"), key=lambda p: json.loads(p.read_text())["index"]):
        process = json.loads(path.read_text())
        if (out / process["directory"] / "records.json").exists():
            saved = normalize_deadline_records(json.loads((out / process["directory"] / "records.json").read_text()))
            for record in saved:
                record["swap_observed"] = process.get("swap_observed")
            records.extend(saved)
        else:
            records.extend(extract(out, process, minimum > 0, source_rows))
        print("Extracted " + process["directory"], flush=True)
    if len(records) != 1260:
        raise ValueError("Expected 1260 scheduled attempts, including unexecuted tails after a crash")
    run.write(out / "analysis/extracted.json", records)
    tables_dir = Path((run.DATA / "tables-path.txt").read_text().strip())
    binary = tables_dir.parent / "loader/ssb_reference"
    with (out / "analysis/reference.json").open("wb") as stdout, (out / "analysis/reference.stderr").open("wb") as stderr:
        subprocess.run([str(binary), str(run.DATA / "native")], stdout=stdout, stderr=stderr, check=True)
    reference = json.loads((out / "analysis/reference.json").read_text())
    ssb_check(records, reference)
    for record in records:
        if record["query_id"] == "topn_02_order_by_projection" and record["outcome"] == "executed":
            actual = Counter(map(tuple, record["rows"]))
            valid = [row[1] for row in record["rows"]] == top and not (actual - top_pairs)
            record["independent_correctness"] = "oracle-pass" if valid else "oracle-fail"
    import validate
    binaries = validate.build_tools(out)
    physical = json.loads((out / "analysis/physical-oracle.json").read_text())
    checks = validate.check_projections(out, series, records, physical, binaries["check_integer_payload"])
    run.write(out / "analysis/projection-checks.json", checks)
    comparisons = compare_answers(out, series, records, binaries["normalize_payload"])
    tables(out, series, records, comparisons)
    print((out / "analysis/summary.json").read_text()[:2500], flush=True)


if __name__ == "__main__":
    main()
