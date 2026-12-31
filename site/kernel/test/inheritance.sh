#!/usr/bin/env bash
# The native inheritance engine against Gleam on the BEAM, which is always the reference.
#   site/kernel/test/inheritance.sh         a few seeds, under a minute
#   site/kernel/test/inheritance.sh --all   more states, and the bytes of experiments/inheritance/exploratory/seeds.csv
# First the complete state and both random streams of every soul: after the first life, at every death and rebirth, and
# after the second life. Then the CSV. Needs Gleam, Erlang and Cargo.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
mode=${1:-quick}
[[ $# -le 1 && ($mode == quick || $mode == --all) ]] || { echo "usage: inheritance.sh [--all]" >&2; exit 2; }

cargo test --quiet --locked --manifest-path native/viva_inheritance/Cargo.toml >&2
# The engine of the site, compiled for this machine, has to repeat test/math.txt and test/lives.txt too.
cargo test --quiet --locked --release --manifest-path site/kernel/Cargo.toml >&2
make --silent native-inheritance >&2
gleam build >&2
program=priv/native/viva_inheritance
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

# first seed, seeds, seconds. In the first three some souls are liberated. In the fourth one sees the clear light with
# karma left, and comes back. The early window closes at 600 seconds.
cases=("401 1 1" "55 1 2" "534 1 3" "6299 1 40" "1 1 600" "9500 1 1800")
[[ $mode == --all ]] && cases+=("1 1500 1" "1 500 2" "1 200 3" "1 32 60" "1 16 600" "2 1 599" "2 1 601" "9500 32 1800")
# Long enough to fill a bank of 512 memories and forget.
[[ $mode == --all ]] && cases+=("1 2 12000")

compare() {
  local first=$1 seeds=$2 seconds=$3 name="$out/$1-$2-$3"
  gleam run --no-print-progress -m inheritance_trace -- "$first" "$seeds" "$seconds" 2> "$name.err" > "$name.beam" ||
    { cat "$name.err" >&2; return 1; }
  "$program" --first-seed="$first" --seeds="$seeds" --seconds="$seconds" --trace > "$name.native"
  cmp "$name.beam" "$name.native"
  echo "state: $seeds seeds from $first, $seconds s: $(grep -c ^death "$name.beam") deaths," \
    "$(grep -c ^liberated "$name.beam" || true) liberated, $(wc -c < "$name.beam") bytes identical"
}

jobs=()
for case in "${cases[@]}"; do
  # shellcheck disable=SC2086
  compare $case & jobs+=($!)
done
failed=0
for job in "${jobs[@]}"; do wait "$job" || failed=1; done
((failed == 0)) || { echo "the engines disagree" >&2; exit 1; }

csv() { gleam run --no-print-progress -- inheritance "$@" 2> "$out/csv.err" || { cat "$out/csv.err" >&2; return 1; }; }
if [[ $mode == --all ]]; then
  expected=$(sha256sum < experiments/inheritance/exploratory/seeds.csv)
  actual=$(csv --first-seed=9500 --seeds=160 --per-seed --engine=native | sha256sum)
else
  expected=$(csv --seeds=2 --seconds=600 --per-seed --engine=beam | sha256sum)
  actual=$(csv --seeds=2 --seconds=600 --per-seed --engine=native | sha256sum)
fi
[[ $actual == "$expected" ]] || { echo "the CSV differs: $actual, expected $expected" >&2; exit 1; }
echo "csv: identical, sha256 ${actual%% *}"
