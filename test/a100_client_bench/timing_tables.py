#!/usr/bin/env python3
"""Export collected timing metadata only; never open or validate SQL payload."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import statistics


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tables(series, records):
    metric = series.get("metric", "client_full_output_ms")
    summary = []
    for case in series["cases"]:
        group = [r for r in records if r["case_id"] == case["id"] and r["phase"] != "session-first"]
        row = dict(case_id=case["id"], query_id=case["query_id"],
                   statement_index=case["statement_index"],
                   profile=series.get("profile"), scale=series.get("scale"),
                   output_row_limit=series.get("output_row_limit"),
                   summary_scope=series.get("summary_scope"))
        for phase in ("cold", "hot1", "hot2", "hot3"):
            matches = [r for r in group if r["phase"] == phase]
            if len(matches) != 1:
                raise ValueError(f"Expected one scheduled record for {case['id']}/{phase}")
            item = matches[0]
            row[phase + "_status"] = item["outcome"]
            for field in (metric, "requested_result_ms", "summary_ms", "generated_execute_ms", "fetch_ms",
                          "rows_returned", "rows_shown"):
                row[phase + "_" + field] = item.get(field)
        hot = [r[metric] for r in group
               if r["phase"].startswith("hot") and r["temperature_status"].startswith("hot")
               and r["outcome"] == "executed"]
        row.update(hot_median_ms=statistics.median(hot) if len(hot) == 3 else None,
                   hot_min_ms=min(hot) if hot else None, hot_max_ms=max(hot) if hot else None,
                   correctness="deferred-host-only-after-user-shutdown")
        summary.append(row)
    session = [r for r in records if r["phase"] == "session-first"]
    session.sort(key=lambda r: r["position"])
    return summary, session


def export(source, destination):
    series = json.loads((source / "series.json").read_text(encoding="utf-8"))
    records = json.loads((source / "attempts.json").read_text(encoding="utf-8"))
    summary, session = tables(series, records)
    destination.mkdir(parents=True, exist_ok=False)
    write_csv(destination / "attempts.csv", records)
    write_csv(destination / "first-and-three-repeats.csv", summary)
    write_csv(destination / "long-session.csv", session)
    with (destination / "scope.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(engine=series["engine"], planned_attempts=series["planned_attempts"],
                       records=len(records), outcomes=dict(Counter(r["outcome"] for r in records)),
                       expressions=len(summary), long_session_positions=len(session),
                       correctness="deferred-host-only-after-user-shutdown",
                       payload_files_opened=0), stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.source, args.out)


if __name__ == "__main__":
    main()
