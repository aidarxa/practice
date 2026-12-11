#!/usr/bin/env bash
# Resume only the never-started suffix; no result verification.
set -euo pipefail
root=$1
publish=$2
bench="$root/source/test/olap_compare_bench"
out="$root/run-resident-v1"
export LC_ALL=C TZ=UTC
test "$(wc -l < /proc/swaps)" -gt 1
printf 'collect-resumed-preload-v2\n' > "$root/stage.txt"
python3 "$bench/run.py" resume --out "$out" \
  --continuation-json "$out/preload-continuation-v2/policy.json" > "$root/collect-resume-preload-v2.log" 2>&1
printf 'publish-native-times\n' > "$root/stage.txt"
python3 "$bench/preliminary.py" --out "$out" --publish "$publish" > "$root/preliminary.log" 2>&1
printf 'export-native-metadata\n' > "$root/stage.txt"
python3 "$bench/timing_only.py" --out "$out" > "$root/timing-only.log" 2>&1
printf 'publish-report\n' > "$root/stage.txt"
python3 "$bench/export.py" --out "$out" --publish "$publish" > "$root/export.log" 2>&1
printf 'complete\n' > "$root/stage.txt"
