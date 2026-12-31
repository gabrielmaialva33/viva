#!/usr/bin/env bash
# Prints the raw values of the confirmatory run (confirmatory/seeds.csv) to stdout. About 25 minutes on 24 cores.
# With the first seed of a shard, prints only that shard: run.sh 110000
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
gleam build >&2 # the first build writes warnings to stdout, which would end up in the CSV
shards=${1:-$(awk -F, '$4 == "main" { print $1 }' experiments/inheritance/confirmatory/plan.csv)}
echo "seed,world,arm,metric,value"
for first in $shards; do
  gleam run --no-print-progress -- inheritance --seeds=32 --first-seed="$first" --per-seed | tail -n +2
done
