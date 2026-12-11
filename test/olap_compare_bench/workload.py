#!/usr/bin/env python3
"""Freeze the native Text manifest and its explicitly bounded flat equivalent."""
import importlib.util
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("compare_manifest", ROOT / "olap_bench/tools/cold_baseline.py")
baseline = importlib.util.module_from_spec(spec)
saved_path = list(sys.path)
spec.loader.exec_module(baseline)
sys.path[:] = saved_path
EXCLUDED = {
    "health_02_count_customer": "Dimension-only count has no fact-rooted flat equivalent.",
    "health_03_count_part": "Dimension-only count has no fact-rooted flat equivalent.",
    "health_04_count_supplier": "Dimension-only count has no fact-rooted flat equivalent.",
    "health_05_count_ddate": "Dimension-only count has no fact-rooted flat equivalent.",
    "proj_05_select_star_small_dimension": "Dimension-only projection has no fact-rooted flat equivalent.",
    "custom1": "Flat dates describe lo_orderdate, not the OR with lo_commitdate.",
}
BOOL_QUERIES = {"proj_04_boolean_expr", "nullable_is_null"}
BOOL_STATEMENTS = {("three_valued_logic", 1), ("three_valued_logic", 2)}


def cases():
    selected = [c for c in baseline.manifest_cases(ROOT / "olap_bench/manifest.json")
                if c["status"] in ("current", "current_heavy")]
    assert len(selected) == 66
    return [c for c in selected if c["class_id"] == "07_ssb_standard"] + [
        c for c in selected if c["class_id"] != "07_ssb_standard"]


def from_tables(sql):
    match = re.search(r"\bfrom\b(.*?)(?=\bwhere\b|\bgroup\s+by\b|\border\s+by\b|\blimit\b|$)",
                      sql, re.I | re.S)
    if not match:
        raise ValueError("Missing supported FROM clause")
    tables, aliases = [], {}
    for item in match[1].split(","):
        tokens = item.split()
        if len(tokens) not in (1, 2):
            raise ValueError("Unsupported table reference: " + item)
        tables.append(tokens[0].lower())
        aliases[tokens[-1].lower()] = tokens[0].lower()
    return match, tables, aliases


def flat_sql(sql, schema):
    match, tables, aliases = from_tables(sql)
    if "lineorder" not in tables:
        raise ValueError("Flat query must be fact-rooted")
    prefix, suffix = sql[:match.start()], sql[match.end():]
    if re.fullmatch(r"\s*select\s+\*\s*", prefix, re.I):
        prefix = "SELECT " + ", ".join(col["name"] for table in tables for col in schema[table]) + "\n"
    result = prefix + "FROM lineorder_flat\n" + suffix
    for alias in aliases:
        result = re.sub(r"\b" + re.escape(alias) + r"\.", "", result, flags=re.I)
    for left, right in [("lo_custkey", "c_custkey"), ("lo_suppkey", "s_suppkey"),
                        ("lo_partkey", "p_partkey"), ("lo_orderdate", "d_datekey")]:
        result = re.sub(r"\b" + left + r"\s*=\s*" + right + r"\b", "TRUE", result, flags=re.I)
    return result.strip()


def effective(case, engine, variant, schema):
    sql = case["sql"]
    changes = []
    if variant == "flat":
        sql = flat_sql(sql, schema)
        changes.append("Flattened validated PK/FK joins; retained filters, output width and SQL LIMIT.")
    if engine == "clickhouse" and variant == "star" and case["query_id"] == "custom1":
        sql = (
            "SELECT d_year, sum(lo_revenue)\n"
            "FROM lineorder INNER JOIN ddate ON (lo_orderdate=d_datekey OR lo_commitdate=d_datekey)\n"
            "WHERE d_year>=1992 AND d_year<=1997\nGROUP BY d_year"
        )
        changes.append("Equivalent explicit OR INNER JOIN for ClickHouse; original OR and multiplicity retained.")
    return sql, changes


def result_types(case, schema):
    sql = case["sql"]
    match, tables, aliases = from_tables(sql)
    head = sql[:match.start()].strip()[6:].strip()
    lookup = {c["name"]: c["kind"] for cols in schema.values() for c in cols}
    if head == "*":
        return [col["kind"] for table in tables for col in schema[table]]
    if case["query_id"] in BOOL_QUERIES or (case["query_id"], case["statement_index"]) in BOOL_STATEMENTS:
        return ["boolean"]
    # This frozen corpus has no commas inside SELECT functions.
    expressions = head.split(",")
    kinds = []
    for expression in expressions:
        expression = re.sub(r"\s+as\s+\w+\s*$", "", expression.strip(), flags=re.I)
        expression = re.sub(r"\b\w+\.", "", expression)
        if re.search(r"\bavg\s*\(", expression, re.I):
            kinds.append("float")
        elif expression in lookup:
            kinds.append(lookup[expression])
        else:
            kinds.append("integer")
    return kinds


def schedule(selected):
    for case in selected:
        yield "isolated-" + case["id"], [
            {"case": case, "phase": "cold" if n == 0 else f"hot{n}", "trial": n} for n in range(4)]
    yield "long-session", [{"case": case, "phase": "session-first", "trial": 0} for case in selected]
