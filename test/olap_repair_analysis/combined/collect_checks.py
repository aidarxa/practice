#!/usr/bin/env python3
"""Отдельный сбор проверок; Python не измеряет время и не разбирает ответы."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "olap_bench/tools"))
import cold_baseline as baseline

having = baseline.load("repair_having_runner", "test/olap_repair_analysis/having/run.py")


def environment(run, directory, reuse, traces=False):
    directory.mkdir()
    for name in ("appdb", "modules", "tmp"):
        (directory / name).mkdir()
    config = directory / "crystal.conf"
    config.write_text(having.configuration(
        (run / "corpus-v1/off/crystal.conf").read_text(), directory, traces, reuse))
    values = dict(line.split("=", 1) for line in config.read_text().splitlines())
    env = dict(os.environ, LC_ALL="C", CRYSTAL_CONFIG=str(config),
               CRYSTAL_DATA_DIR=values["data_dir"], CRYSTAL_DEVICE_NAME=values["device_name"],
               CRYSTAL_PCUDA_MANIFEST=values["pcuda_manifest"],
               CRYSTAL_REPAIR_MEMORY_VARIANT="rowids-combined", CRYSTAL_REPAIR_ROWREFS="on",
               CRYSTAL_JIT_OVERLAP_EXPERIMENT="off",
               ACPP_APPDB_DIR=str(directory / "appdb"), TMPDIR=str(directory / "tmp"),
               ACPP_ADAPTIVITY_LEVEL="1", ACPP_ALLOCATION_TRACKING="1")
    for name in ("PERF_READY_FD", "CRYSTAL_REPAIR_FAIL_DEVICE_ATTEMPT",
                 "CRYSTAL_REPAIR_ALLOCATION_LOG", "CRYSTAL_REPAIR_PAGE_BYTES",
                 "CRYSTAL_REPAIR_HOST_BUDGET_BYTES"):
        env.pop(name, None)
    return env


def invoke(directory, argv, env, stdin="", **metadata):
    command = baseline.timed_command(argv, directory / "native.time.json", directory / "stderr.txt")
    baseline.write_json(directory / "command.json", dict(
        command=command, binary_sha256=baseline.sha(Path(argv[0])),
        environment={k: v for k, v in env.items()
                     if k.startswith(("CRYSTAL_", "ACPP_", "HIP_", "HSA_")) or
                     k in ("LC_ALL", "TMPDIR", "PATH", "LD_LIBRARY_PATH")}, **metadata))
    (directory / "stdin.sql").write_text(stdin)
    with (directory / "stdin.sql").open("rb") as source, (directory / "stdout.txt").open("wb") as out, (
            directory / "timer.stderr").open("wb") as err:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=source, stdout=out, stderr=err,
                                 start_new_session=True)
        try:
            code = child.wait(timeout=1800)
        except BaseException:
            baseline.stop_child(child)
            raise
    baseline.write_json(directory / "exit.json", dict(returncode=code))
    with (directory.parent / "actions.jsonl").open("a") as log:
        log.write(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(),
            action="отдельная проверка связки", reason="сбор отдельно от разбора и серий скорости",
            directory=str(directory), command=command, exit=code), ensure_ascii=False) + "\n")
    if code:
        raise RuntimeError("Неуспешная проверка: " + str(directory))
    print(directory.name, "exit=0", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    output.mkdir()
    cases = baseline.manifest_cases(ROOT / "olap_bench/manifest.json")
    lookup = {case["query_id"]: case for case in cases}
    memory = json.loads((ROOT / "build/olap-repair-analysis/memory-20261205-v1/parameters-v1/cases.json").read_text())
    aggregate = json.loads((ROOT / "build/olap-repair-analysis/having-20261204-v1/sf10-parameters-v1/cases.json").read_text())
    parameters = [dict(case, id="memory-" + case["id"]) for case in memory]
    parameters += [dict(case, id="having-" + case["id"]) for case in aggregate]
    baseline.write_json(output / "parameters.json", parameters)
    for reuse in ("off", "on"):
        for name in ("repair_set_having_checks", "repair_set_having_edge_checks"):
            directory = output / (reuse + "-" + name)
            env = environment(run, directory, reuse)
            invoke(directory, [str(run / "build" / name)], env)
        for name in ("proj_join_02_star_customer", "stress_01_wide_star_customer"):
            directory = output / (reuse + "-fetch-" + name)
            env = environment(run, directory, reuse)
            invoke(directory, [str(run / "build/repair_set_fetch_checks"),
                               str(ROOT / "olap_bench" / lookup[name]["path"])], env)
        directory = output / (reuse + "-parameters")
        env = environment(run, directory, reuse)
        items, text = baseline.workload(parameters, 1, 1000)
        invoke(directory, [str(run / "build/repair_set_cli")], env, text, items=items)
    for name in ("q11", "q12", "q13", "q21", "q22", "q23", "q31", "q32", "q33", "q34", "q41", "q42", "q43"):
        directory = output / ("manual-" + name)
        env = environment(run, directory, "on")
        invoke(directory, [str(ROOT / "build/pcuda-release" / ("ssb_" + name)),
                           str(ROOT / "data/ssb/sf10"), "2"], env)
    baseline.write_json(output / "collection-complete.json", dict(processes=23))


if __name__ == "__main__":
    main()
