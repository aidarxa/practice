#!/usr/bin/env bash
# Collect every measured process before starting any oracle/trace/statistical analysis.
set -euo pipefail
if [[ $# != 1 ]]; then
    echo "usage: bash olap_bench/tools/run_cold_baseline.sh PREPARED-SERIES" >&2
    exit 2
fi
root=$(cd -- "$(dirname -- "$0")/../.." && pwd)
series=$(realpath -- "$1")
cd -- "$root"
[[ -f "$series/series.json" && ! -e "$series/actions.jsonl" ]]
exec 9>"$(dirname -- "$series")/active-collection.lock"
flock -n 9 || { echo "Another cold-baseline pipeline holds the GPU collection lock" >&2; exit 1; }
phase=collect
trap 'status=$?; printf "%s\t%s\n" "$phase" "$status" > "$series/pipeline-exit.tsv"' EXIT
printf '%s\n' "$phase" > "$series/pipeline-phase"
python3 olap_bench/tools/cold_baseline.py collect --series "$series" \
    > "$series/collector.stdout" 2> "$series/collector.stderr"
phase=analyze
printf '%s\n' "$phase" > "$series/pipeline-phase"
python3 olap_bench/tools/cold_baseline.py analyze --series "$series" \
    > "$series/analyzer.stdout" 2> "$series/analyzer.stderr"
phase=oracle
printf '%s\n' "$phase" > "$series/pipeline-phase"
python3 olap_bench/tools/validate_cold_baseline.py --series "$series" \
    > "$series/oracle.stdout" 2> "$series/oracle.stderr"
phase=complete
printf '%s\n' "$phase" > "$series/pipeline-phase"
