#!/usr/bin/env bash
# Offline orchestration only. The query times come exclusively from native CLI timers.
set -euo pipefail
root=$1
publish=$2
bench="$root/source/test/olap_compare_bench"
out="$root/run-resident-v1"
export LC_ALL=C TZ=UTC
test "$(wc -l < /proc/swaps)" -gt 1
test -f "$root/validation-policy.json"
printf 'prepare\n' > "$root/stage.txt"
python3 "$bench/run.py" prepare --out "$out" --memory-bytes 20000000000 --threads 12 \
  > "$root/prepare.log" 2>&1
cp "$root/validation-policy.json" "$out/validation-policy.json"
printf 'collect\n' > "$root/stage.txt"
python3 "$bench/run.py" collect --out "$out" > "$root/collect.log" 2>&1
printf 'publish-native-times\n' > "$root/stage.txt"
python3 "$bench/preliminary.py" --out "$out" --publish "$publish" > "$root/preliminary.log" 2>&1
printf 'export-native-metadata\n' > "$root/stage.txt"
python3 "$bench/timing_only.py" --out "$out" > "$root/timing-only.log" 2>&1
printf 'publish-report\n' > "$root/stage.txt"
python3 "$bench/export.py" --out "$out" --publish "$publish" > "$root/export.log" 2>&1
printf 'complete\n' > "$root/stage.txt"
