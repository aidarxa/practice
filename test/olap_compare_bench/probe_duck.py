#!/usr/bin/env python3
from pathlib import Path
import subprocess
import run

root = run.ROOT.parent / "preflight"
text = "\n".join([
    ".bail off", ".timer on", ".mode csv", ".headers on", '.nullvalue "\\\\N"',
    f".print {run.PREFIX}0__",
    "SELECT 17 AS toy_integer, '  a,b  ' AS toy_text, CAST(NULL AS INTEGER) AS toy_null;",
    f".print {run.PREFIX}1__", "SELECT missing_probe_column;",
    f".print {run.PREFIX}2__", "SELECT 19 AS toy_integer;",
    f".print {run.PREFIX}3__", ".quit", "",
])
result = subprocess.run([str(run.DUCK), "-no-init", "-batch", ":memory:"],
                        input=text, capture_output=True, text=True)
(root / "duckdb-v2.stdin").write_text(text)
(root / "duckdb-v2.stdout").write_text(result.stdout)
(root / "duckdb-v2.stderr").write_text(result.stderr)
print(result.stdout)
print(result.stderr)
