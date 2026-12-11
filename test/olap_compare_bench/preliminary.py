#!/usr/bin/env python3
"""Publish already-collected native timings without waiting for payload sorting."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import statistics
import continuation
import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--publish", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    complete = json.loads((out / "collection-complete.json").read_text())
    policy_path = out / "validation-policy.json"
    skipped = policy_path.is_file() and json.loads(policy_path.read_text()).get("skip_result_validation") is True
    validation = "skipped by user request; not revalidated" if skipped else "pending; not a correctness verdict"
    paths = sorted(out.glob("*/*/*/process.json"), key=lambda path: json.loads(path.read_text())["index"])
    records = []
    for path in paths:
        process = json.loads(path.read_text())
        for record in analyze.normalize_deadline_records(json.loads(path.with_name("records.json").read_text())):
            record["preload_profile"] = process.get("preload_profile", continuation.profile(process["engine"]))
            records.append(record)
    evidence = args.publish / "evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    groups = {}
    for record in records:
        groups.setdefault((record["engine"], record["variant"], record["id"]), []).append(record)
    rows = []
    for (engine, variant, identity), attempts in groups.items():
        row = dict(engine=engine, variant=variant, id=identity,
                   native_metric=attempts[0]["native_metric"],
                   unit="ms", payload_validation=validation)
        for attempt in attempts:
            phase = attempt["phase"].replace("-", "_")
            row[phase + "_ms"] = attempt["timing_ms"] if attempt["outcome"] == "executed" else None
            row[phase + "_status"] = attempt["outcome"]
            row[phase + "_position"] = attempt["position"]
            row[phase + "_preload_profile"] = attempt["preload_profile"]
        hot = [a["timing_ms"] for a in attempts if a["outcome"] == "executed" and
               a["temperature_status"] in ("hot1", "hot2", "hot3")]
        if len(hot) == 3:
            row.update(hot_median_ms=statistics.median(hot), hot_min_ms=min(hot), hot_max_ms=max(hot))
        rows.append(row)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (evidence / "timing_preliminary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    metadata = dict(preliminary=True, timing_collection_complete=complete,
                    timing_rows=len(rows), attempts=len(records),
                    outcomes=dict(Counter(record["outcome"] for record in records)),
                    correctness=validation,
                    source=str(out / "*/*/*/records.json"), performance_final=False)
    (evidence / "timing_preliminary.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
