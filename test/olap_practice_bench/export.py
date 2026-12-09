#!/usr/bin/env python3
"""Verify saved complete answers and export small, portable timing evidence."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import run


def export(source, target):
    if not (source / "collection-complete.json").is_file():
        raise ValueError("Collection must finish before export")
    series = json.loads((source / "series.json").read_text())
    run.baseline.ensure_pristine_inputs(series)
    summary = json.loads((source / "analysis/summary.json").read_text())
    records = [json.loads(line) for line in (source / "analysis/records.jsonl").read_text().splitlines()]
    target.mkdir(parents=True, exist_ok=False)
    answers = []
    for case in series["cases"]:
        candidates = [r for r in records if r["id"] == case["id"] and r["outcome"] == "executed"]
        if not candidates:
            answers.append(dict(id=case["id"], available=False,
                                outcomes=sorted({r["outcome"] for r in records if r["id"] == case["id"]})))
            continue
        first = candidates[0]
        path = source / "answers" / (case["id"] + ".txt.zst")
        digest, size = hashlib.sha256(), 0
        with subprocess.Popen(["zstd", "-q", "-d", "-c", str(path)], stdout=subprocess.PIPE) as archive:
            while block := archive.stdout.read(4 * 1024 * 1024):
                digest.update(block)
                size += len(block)
            if archive.wait():
                raise ValueError("Invalid answer archive: " + case["id"])
        if digest.hexdigest() != first["answer_sha256"]:
            raise ValueError("Saved answer differs from the original full result")
        answers.append(dict(id=case["id"], available=True, file=str(path.relative_to(source)),
                            row_count=first["row_count"], columns=first["columns"],
                            correctness=first["correctness"], source_process=first["process"],
                            source_phase=first["phase"], bytes_uncompressed=size,
                            sha256_uncompressed=digest.hexdigest(), sha256_compressed=run.digest(path),
                            repeated_body_byte_equality=[r["body_sha256"] == first["body_sha256"]
                                                        for r in candidates]))
    for name in ("summary.csv", "attempts.csv", "records.jsonl"):
        shutil.copyfile(source / "analysis" / name, target / name)
    native = {}
    for suffix in (".compile.status", ".link.status"):
        paths = list((source / "processes").rglob("*" + suffix))
        native[suffix] = dict(count=len(paths), statuses=dict(Counter(p.read_text().strip() for p in paths)))
    metadata = dict(
        version=series["version"], source_directory=str(source.relative_to(run.ROOT)),
        timing_model=series["timing_model"], jobs=series["jobs"], overlap=series["overlap"],
        reuse=series["reuse"], traces=series["traces"], output_limit="all",
        outcomes=summary["outcomes"], correctness=summary["correctness"], ssb_checks=summary["ssb_checks"],
        attempts=summary["attempts"], processes=summary["processes"],
        hot_without_module_work=summary["repeats_without_module_work"],
        native_build_statuses=native, protected_sha256=series["protected_sha256"],
        answers_verified=sum(a["available"] for a in answers), answer_index=answers,
        environment_inventory=str((source / "inventory").relative_to(run.ROOT)),
        completed_utc=run.stamp(),
        scope="One plain cold +three immediate hot per statement, one 66-statement SSB-first session. "
              "64 complete archived answers; oracle coverage is explicit, not all answers are independently verified.")
    run.write(target / "baseline.json", metadata)
    print(json.dumps({k: v for k, v in metadata.items() if k not in
                     ("answer_index", "protected_sha256")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.series.resolve(), args.out.resolve())
