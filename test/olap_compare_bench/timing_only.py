#!/usr/bin/env python3
"""Export collected metadata only; never read, sort or validate answer payloads."""
import argparse
import json
from pathlib import Path

import analyze
import run
import continuation


STATUS = "skipped-user-request"


def prepare_summary(out):
    policy_path = out / "validation-policy.json"
    policy = json.loads(policy_path.read_text())
    if policy.get("skip_result_validation") is not True:
        raise ValueError("Timing-only publication requires an explicit validation waiver")
    if policy.get("series_directory") != str(out):
        raise ValueError("Validation waiver belongs to another series")
    if not (out / "collection-complete.json").is_file():
        raise ValueError("Collection must finish before final publication")
    run.no_engines()
    target = out / "analysis"
    marker = out / "validation-skipped.json"
    if marker.is_file() and (target / "summary.json").is_file():
        return json.loads((target / "summary.json").read_text())
    series = json.loads((out / "series.json").read_text())
    complete = json.loads((out / "collection-complete.json").read_text())
    paths = sorted(out.glob("*/*/*/process.json"), key=lambda path: json.loads(path.read_text())["index"])
    expected_instances = series["instances"]
    if len(paths) != expected_instances or complete["instances"] != expected_instances:
        raise ValueError("Completed instance count differs from the frozen schedule")
    records = []
    for index, path in enumerate(paths):
        process = json.loads(path.read_text())
        if process["index"] != index:
            raise ValueError("Collected instances are not an uninterrupted prefix")
        raw = json.loads(path.with_name("records.json").read_text())
        for record in analyze.normalize_deadline_records(raw):
            record.update(independent_correctness=STATUS, swap_observed=process.get("swap_observed"),
                          preload_profile=process.get("preload_profile", continuation.profile(process["engine"])))
            records.append(record)
    if len(records) != series["attempts"]:
        raise ValueError("Attempt count differs from the frozen schedule")
    target.mkdir(exist_ok=True)
    if any((target / name).exists() for name in
           ("attempts.jsonl", "attempts.csv", "summary.csv", "summary.json", "comparisons.json")):
        raise ValueError("Existing native metadata must be archived before regeneration")
    analyze.tables(out, series, records, [], validation_status=STATUS)
    run.write(marker, dict(
        status=STATUS, policy=policy, result_payloads_read=False, oracle_executed=False,
        normalization_executed=False, sort_executed=False,
        deadline_metadata_normalized=True,
        input="Existing records.json/process.json only; no new SQL",
        prior_validation_is_not_a_new_series_verdict=True))
    return json.loads((target / "summary.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = prepare_summary(args.out.resolve())
    print(json.dumps({key: value for key, value in summary.items() if key != "table"}, indent=2))


if __name__ == "__main__":
    main()
