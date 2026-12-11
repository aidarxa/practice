#!/usr/bin/env python3
"""Full saved-answer oracles after collection, never a new benchmark SQL."""
import json
from pathlib import Path
import subprocess

import repair_validation
import run


def build_tools(out):
    root = out / "analysis/tools"
    root.mkdir(exist_ok=False)
    binaries = {}
    for name in ("check_integer_payload", "normalize_payload"):
        source = Path(__file__).with_name(name + ".cpp")
        binary = root / name
        argv = ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Wpedantic", str(source), "-o", str(binary)]
        with (root / (name + ".stdout")).open("wb") as stdout, (root / (name + ".stderr")).open("wb") as stderr:
            subprocess.run(argv, check=True, stdout=stdout, stderr=stderr)
        run.write(root / (name + ".command.json"), dict(
            argv=argv, source_sha256=run.digest(source), binary_sha256=run.digest(binary),
            purpose="Offline correctness only; never in a measured SQL chain"))
        binaries[name] = str(binary)
    return binaries


def check_projections(out, series, records, physical, binary):
    checks = []
    for config in series["configs"]:
        engine, variant = config["engine"], config["variant"]
        for identity in list(repair_validation.MODES) + list(repair_validation.BOOLEANS):
            answer = out / "answers" / engine / variant / (
                identity + (".csv.gz" if engine == "duckdb" else ".tsv.gz"))
            if not answer.exists():
                continue
            metadata = json.loads(answer.with_suffix(answer.suffix + ".json").read_text())
            cohort = [record for record in records if
                      (record["engine"], record["variant"], record["id"], record["outcome"]) ==
                      (engine, variant, identity, "executed")]
            if identity in repair_validation.BOOLEANS:
                if physical["minimum_revenue"] <= 0:
                    raise ValueError("Constant Boolean oracle requires positive native revenue")
                check = repair_validation.constant_answer(
                    answer, engine, repair_validation.BOOLEANS[identity], physical["rows"])
                for record in cohort:
                    if record["answer_sha256"] != check["expected_sha256"] or record["row_count"] != check["rows"]:
                        raise ValueError("Full Boolean repeat checksum/count mismatch")
                    record.update(independent_correctness="oracle-pass",
                                  oracle_method="complete-independent-boolean-stream")
            else:
                argv = [binary, repair_validation.MODES[identity], str(run.DATA / "native"),
                        "csv" if engine == "duckdb" else "tsv"]
                label = engine + "-" + variant + "-" + identity
                directory = out / "analysis/tools"
                with (directory / (label + ".gzip.stderr")).open("wb") as errors:
                    archive = subprocess.Popen(["gzip", "-d", "-c", str(answer)], stdout=subprocess.PIPE, stderr=errors)
                    try:
                        result = subprocess.run(argv, stdin=archive.stdout, capture_output=True, timeout=600)
                        archive.stdout.close()
                        archive_rc = archive.wait(timeout=60)
                    finally:
                        if archive.poll() is None:
                            archive.kill()
                            archive.wait()
                (directory / (label + ".stdout")).write_bytes(result.stdout)
                (directory / (label + ".stderr")).write_bytes(result.stderr)
                run.write(directory / (label + ".command.json"), dict(
                    argv=argv, input_gzip=str(answer), returncode=result.returncode, gzip_returncode=archive_rc))
                if result.returncode or archive_rc:
                    raise ValueError("Complete native projection oracle failed: " + label)
                check = json.loads(result.stdout)
                if check["rows"] != physical["rows"]:
                    raise ValueError("Native projection checker consumed the wrong number of rows")
                for record in cohort:
                    directory = engine + "/" + variant + "/" + record["process_tag"]
                    if (directory, record["phase"]) == (metadata["source_process"], metadata["source_phase"]):
                        record.update(independent_correctness="oracle-pass",
                                      oracle_method="complete-independent-source-multiset")
            checks.append(dict(engine=engine, variant=variant, id=identity, **check))
            print("Full native oracle: " + engine + "/" + variant + "/" + identity, flush=True)
    return checks
