#!/usr/bin/env python3
"""Проверка точного копирования синтетических полей; не таймер."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

binary, root = map(Path, sys.argv[1:])
directory = Path(tempfile.mkdtemp(prefix="timing-json-", dir=root))
path = directory / "synthetic.json"
subprocess.run([str(binary), str(path)], check=True)
actual = json.loads(path.read_text())
expected = dict(
    timing_model='unit-test"json', logical_rows=12345, copied_rows=5, offset=99,
    summary_ms=99.5, execute_ms=11.125, fetch_ms=7.25, sql_to_pcuda_ms=0.125,
    prepare_ms=15, codegen_ms=13, compile_ms=3.75, load_ms=4, build_elapsed_ms=2,
    compile_wall_sum_ms=1.5, compile_user_sum_ms=1, compile_system_sum_ms=0.5,
    link_wall_sum_ms=2.5, link_user_sum_ms=2, link_system_sum_ms=0.25,
    page_materialize_ms=5.75, copy_and_append_ms=6.125, pages=3, largest_page_rows=7,
    cpu_preflight_bytes=123456, startup_ms=20, data_load_ms=30, main_to_first_result_ms=80,
    plan_codegen=1, module_codegen=2, compiler=3, linker=4, loads=5, symbols=9007199254740993)
if actual != expected:
    raise SystemExit("Synthetic JSON fields differ: " + repr(actual))
print("Synthetic timing fields preserved exactly:", path)
