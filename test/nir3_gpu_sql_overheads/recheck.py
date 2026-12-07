#!/usr/bin/env python3
"""Reconcile the archived practice results offline; no GPU, compiler or timers."""
import argparse
from collections import Counter
import csv
from decimal import Decimal as D
import hashlib
import importlib.util
import json
from pathlib import Path
import re
from statistics import mean, median
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
WARM = ROOT / "build/pcuda-text-warm/run-QuGygv1q"
SHORT = ROOT / "build/ssb-csv"
OFF = ROOT / "build/ssb-no-reuse-o1oc1rdv/results"
NATIVE = ROOT / "build/ssb-native-validation/native-wbk9h9_l"
SM = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
SPRING_FIELDS = ("prepare_ms", "codegen_ms", "compile_ms", "library_load_ms",
                 "execute_ms", "host_fetch_ms", "engine_ms", "total_query_ms")
EVENTS = ("plan_codegen", "module_codegen", "compiler", "linker", "loads", "symbols")


def require(ok, description):
    if not ok:
        raise ValueError(description)


def module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def sheet(path, name):
    """Read stored OOXML cell values; Excel, recalculation and macros are unnecessary."""
    with ZipFile(path) as z:
        strings = ["".join(si.itertext()) for si in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        sheets = ET.fromstring(z.read("xl/workbook.xml")).find(SM + "sheets")
        rid = next(s.get(REL + "id") for s in sheets if s.get("name") == name)
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        target = next(s.get("Target") for s in rels if s.get("Id") == rid)
        data = ET.fromstring(z.read(target.lstrip("/") if target.startswith("/") else "xl/" + target))
        for row in data.iter(SM + "row"):
            cells = {}
            for c in row.findall(SM + "c"):
                val = c.findtext(SM + "v")
                if val is not None:
                    cells[re.sub(r"\d+", "", c.get("r"))] = strings[int(val)] if c.get("t") == "s" else val
            yield cells


def csv_rows(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def legacy_blocks(path):
    text = path.read_text()
    split = re.split(r"^Total time: (\S+) ms\s*$", text, flags=re.M)
    require(len(split) == 9, f"{path}: expected four trials")
    blocks = []
    for part in split[:-1:2]:
        rows = []
        for line in part.strip().splitlines():
            if line.startswith("Result count: "):
                require(len(rows) == int(line.split(":")[1]), f"{path}: count")
            elif line.startswith("Result: "):
                rows.append((int(line.split(":")[1]),))
            else:
                rows.append(tuple(map(int, line.split())))
        blocks.append(Counter(rows))
    printed = re.fullmatch(r"Mean time: (\S+) ms", split[-1].strip())
    require(printed is not None, f"{path}: missing printed mean")
    return [D(i) for i in split[1::2]], D(printed[1]), blocks


def legacy_key(value, group, conv):
    """Project a native oracle *output* to the legacy display domain, offline only."""
    if not isinstance(value, str):
        return value
    if group.endswith("_nation"):
        return conv.NATION_TO_ID[value]
    if group.endswith("_city"):
        nations = [i for i, n in enumerate(conv.NATIONS) if n[:9].ljust(9) == value[:-1]]
        require(len(nations) == 1, f"Ambiguous historical city: {value!r}")
        return conv.city_to_id(value, nations[0], "audit", 0)
    require(group in ("p_category", "p_brand1") and re.fullmatch(r"MFGR#[1-5][1-5]\d*", value),
            f"Unexpected historical key {group}: {value!r}")
    cat = conv.category_to_id(value[:7], conv.mfgr_to_id(value[:6], "audit", 0), "audit", 0)
    return cat if group == "p_category" else conv.brand_to_id(value, cat, "audit", 0)


def audit_current(series, query, count, expected, native):
    base, rows = series
    subset = [r for r in rows if r["query_id"] == query]
    require([(r["phase"], int(r["run_index"])) for r in subset] ==
            [("cold", 0)] + [("run", i) for i in range(1, count+1)], f"{base}: trials {query}")
    for i, r in enumerate(subset):
        require(r["reported_timing_model"] == "pcuda-modules-v1" and
                r["returncode"] == "0" and r["timed_out"] == "False", f"{base}: status {query}")
        if i:
            require(all(r[f"module_{event}_calls"] == "0" for event in EVENTS) and
                    r["module_cache_misses"] == "0", f"{base}: warm module work {query}")
        path = base / "logs" / f"{query}__{r['phase']}_{i}.out"
        cols, data, n = native.PARSER.parse_rows(path.read_text())
        require(n == len(expected) and Counter(native.canonical(query, cols, data)) ==
                Counter(map(tuple, expected)), f"{path}: native oracle mismatch")
    return subset


def hashes(paths):
    return {label: hashlib.sha256(path.read_bytes()).hexdigest() for label, path in sorted(paths.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--practices", required=True, type=Path, help="parent of Практика and Практика весна")
    parser.add_argument("--legacy", required=True, type=Path, help="directory containing 11.txt … 43.txt")
    parser.add_argument("--out", required=True, type=Path, help="a NEW directory for the offline results")
    args = parser.parse_args()
    native = module("nir_native", "test/ssb_native_data/validate.py")
    conv = module("nir_old_display", "bench/loader/convert.py")
    first, spring = args.practices / "Практика", args.practices / "Практика весна"
    short = SHORT, csv_rows(SHORT / "summary.csv")
    off = OFF, csv_rows(OFF / "summary.csv")
    sycl = csv_rows(ROOT / "sycl.csv", ";")
    rows = [r for r in sheet(spring / "Анализ.xlsx", "crystal-sycl") if r.get("B") == "07_ssb_standard"]
    require(len(rows) == len(sycl) == 52, "Spring SSB sample count")
    for r, s in zip(rows, sycl):
        require((r["B"], r["C"], r["D"]) == (s["class_id"], s["query_id"], s["phase"]) and
                all(abs(D(r[c]) - D(s[k].replace(",", "."))) < D("1e-8")
                    for c, k in zip("EFGHIJKL", SPRING_FIELDS)), "Spring Excel/CSV differ")
    first_rx = {r["J"]: D(r["K"]).quantize(D("0.00001")) for r in sheet(first / "Тесты.xlsx", "Лист1")
                if r.get("J") in native.QUERIES and "K" in r}
    oracle = json.loads((NATIVE / "reference.json").read_text())
    primary = {}
    for prefix, base, files in [("P1", first, ["Тесты.xlsx", "Отчет по практике Абдуллин Айдар М25-502.docx"]),
                                ("P2", spring, ["Анализ.xlsx", "Отчет по практике Абдуллин Айдар М25-502.docx"])]:
        primary.update({prefix + "/" + f: base / f for f in files})
    for p in (ROOT / "sycl.csv", SHORT / "summary.csv", OFF / "summary.csv", NATIVE / "reference.json",
              WARM / "analysis.json", WARM / "rowflow.json", WARM / "inventory/executables.sha256",
              ROOT / "data/ssb/sf10/dataset.manifest"):
        primary[str(p.relative_to(ROOT))] = p
    require((SHORT / "summary.csv").read_bytes() == (WARM / "user-snapshot/summary.csv").read_bytes(),
            "The Q4 snapshot and the short series no longer match")
    summary, samples, byte_matches, bad_means = [], [], [], []
    for q in native.QUERIES:
        txt = q[1:] + ".txt"
        orig, archived = args.legacy / txt, ROOT / "test/queries/result/scale10" / txt
        primary["test_result/" + txt] = orig
        if orig.read_bytes() == archived.read_bytes():
            byte_matches.append(q)
        t, printed, blocks = legacy_blocks(orig)
        require(blocks == legacy_blocks(archived)[2], f"{q}: historical payloads differ")
        columns = (*native.GROUPS[q], "measure")
        expected = Counter(tuple(legacy_key(v, k, conv) for v, k in zip(row, columns))
                           for row in oracle["manual"][q])
        require(all(b == expected for b in blocks), f"{q}: manual native oracle/old display")
        if abs(printed-mean(t[1:])) > D("0.00005"):
            bad_means.append(q)
        old_sql = [r for r in sycl if r["query_id"] == q]
        require([r["phase"] for r in old_sql] == ["cold", "run", "run", "run"], f"{q}: spring phases")
        current = audit_current(short, q, 2, oracle["sql"][q], native)
        no_reuse = audit_current(off, q, 8, oracle["sql"][q], native)
        for label, seq, exec_col in [("spring_sql", old_sql, "execute_ms"), ("rx_short_sql", current, "generated_execute_ms"),
                                     ("rx_reuse_off_sql", no_reuse, "generated_execute_ms")]:
            for i, r in enumerate(seq):
                samples.append(dict(series=label, query=q, index=i, phase=r["phase"], manual_ms="",
                                    sql_total_ms=r["total_query_ms"].replace(",", "."),
                                    execute_ms=r[exec_col].replace(",", "."), fetch_ms=r["host_fetch_ms"].replace(",", ".")))
        for i, v in enumerate(t):
            samples.append(dict(series="rx_legacy_manual", query=q, index=i, phase="first" if not i else "run",
                                manual_ms=v, sql_total_ms="", execute_ms="", fetch_ms=""))
        def warm(seq, col):
            return median(D(r[col].replace(",", ".")) for r in seq[1:])
        total = warm(current, "total_query_ms")
        summary.append(dict(query=q, p1_rx_sf10_xlsx_ms=first_rx[q], spring_sql_a100_sf20_ms=warm(old_sql, "total_query_ms"),
                            legacy_manual_first_ms=t[0], legacy_manual_warm_median_ms=median(t[1:]),
                            legacy_manual_warm_mean_ms=mean(t[1:]).quantize(D("0.000001")), legacy_printed_mean_ms=printed,
                            rx_short_execute_ms=warm(current, "generated_execute_ms"), rx_short_total_ms=total,
                            rx_off_total_ms=warm(no_reuse, "total_query_ms"),
                            descriptive_short_total_over_manual=(total/median(t[1:])).quantize(D("0.0001"))))
    data = json.loads((WARM / "analysis.json").read_text(), parse_float=D)
    q4 = []
    for cohort, entries in sorted(data["sql_samples"].items()):
        if not re.fullmatch(r"r\d\d-plain", cohort):
            continue
        for q in dict.fromkeys(r["query"] for r in entries):
            trials = [r for r in entries if r["query"] == q]
            require([r["repeat"] for r in trials] == list(range(9)), f"{cohort}/{q}: trials")
            q4.append(dict(session=cohort, query=q, first_in_process=q == entries[0]["query"],
                           first_of_form_total_ms=trials[0]["total_query_ms"],
                           first_compiler_calls=trials[0]["module_compiler_calls"],
                           warm8_median_total_ms=median(r["total_query_ms"] for r in trials[1:])))
    require(len(q4) == 35, "Q4 plain sessions")
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "ssb.csv", summary)
    write_csv(args.out / "samples.csv", samples)
    write_csv(args.out / "q4_sessions.csv", q4)
    audit = dict(spring_xlsx_match=len(rows), spring_metrics=list(SPRING_FIELDS),
                 legacy_reference_byte_matches=byte_matches, inconsistent_printed_means=bad_means,
                 legacy_manual_payloads=4*len(summary), native_sql_payloads_short=len(short[1]),
                 native_sql_payloads_reuse_off=len(off[1]), input_sha256=hashes(primary))
    (args.out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(f"{len(summary)} SSB; {len(samples)} timing records; {len(q4)} Q4 session/shape records; {args.out}")


if __name__ == "__main__":
    main()
