#!/usr/bin/env bash
# Speed of the native inheritance engine against the BEAM, on this machine and, with an ssh host, on both together.
#   site/kernel/test/benchmark.sh [ssh host]
#   REMOTE_ERL=<absolute path of erl on the host>, when it is not in the PATH of a remote command
# Under two minutes. Leave both machines idle. It repeats the exploratory seeds, so it uses up no new ones, and every
# run must give the published numbers. Times are of the whole process, from start to exit, on the node itself.
#   BEAM:    shards of 32 seeds, its fastest size (160 at once take 1.5 times as long per seed)
#   native:  the 160 seeds, median of 5
#   cluster: the 160 seeds split by the speed of each node, 20 times over, with ssh in the time
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
host=${1:-}
rounds=20

make --silent native-inheritance >&2
gleam build >&2
published=$(sha256sum < experiments/inheritance/exploratory/seeds.csv)
native=$(gleam run --no-print-progress -- inheritance --first-seed=9500 --seeds=160 --per-seed --engine=native | sha256sum)
[[ $native == "$published" ]] || { echo "native: not the published values" >&2; exit 1; }
work=$(mktemp -d)
remote=
cleanup() {
  rm -rf "$work"
  if [[ -n $remote ]]; then ssh "$host" "rm -rf '$remote'"; fi
}
trap cleanup EXIT
mkdir "$work/app"
cp priv/native/viva_inheritance "$work/"
for app in build/dev/erlang/*/ebin; do
  name=$(basename "$(dirname "$app")")
  mkdir "$work/app/$name" && cp -RL "$app" "$work/app/$name/"
done

# Runs on each node: <engine> <times>, from the folder above. Prints the seconds and the hash of each run.
cat > "$work/measure.sh" <<'EOF'
set -euo pipefail
cd "$(dirname "$0")"
for _ in $(seq "$2"); do
  start=$EPOCHREALTIME
  if [[ $1 == beam ]]; then
    hash=$("${ERL:-erl}" -noshell -pa app/*/ebin -eval "'viva@@main':run(viva)" \
      -extra inheritance --first-seed=9500 --seeds=32 --per-seed | sha256sum)
  else
    hash=$(./viva_inheritance --first-seed=9500 --seeds=160 --seconds=1800 | sha256sum)
  fi
  end=$EPOCHREALTIME
  echo "$(((${end/[.,]/} - ${start/[.,]/}) / 1000)) ${hash%% *}"
done
EOF

if [[ -n $host ]]; then
  ssh "$host" "command -v '${REMOTE_ERL:-erl}'" > /dev/null || { echo "no Erlang on $host: set REMOTE_ERL" >&2; exit 1; }
  remote=$(ssh "$host" 'mktemp -d')
  tar -C "$work" -c . | ssh "$host" "tar -x -C '$remote'"
fi
there() { ssh "$host" "ERL='${REMOTE_ERL:-erl}' bash '$remote/measure.sh' $*"; }

if [[ -n $host ]]; then there beam 1 > "$work/beam.there" & fi
bash "$work/measure.sh" beam 3 > "$work/beam.here"
bash "$work/measure.sh" native 5 > "$work/native.here"
if [[ -n $host ]]; then wait $!; there native 5 > "$work/native.there"; fi

published=$(awk -F, 'NR == 1 || $1 < 9532' experiments/inheritance/exploratory/seeds.csv | sha256sum)
[[ $(cut -d' ' -f2 "$work"/beam.* | sort -u) == "${published%% *}" ]] || { echo "BEAM: not the published values" >&2; exit 1; }
# The program that gave the published values, on both nodes.
[[ $(cut -d' ' -f2 "$work"/native.* | sort -u | wc -l) == 1 ]] || { echo "native: the runs differ" >&2; exit 1; }

median() { sort -n "$1" | awk '{ v[NR] = $1 } END { print v[int((NR + 1) / 2)] }'; }
rate() { awk -v seeds="$1" -v ms="$2" 'BEGIN { printf "%.3f", seeds * 1000 / ms }'; }
row() { # engine, node, seeds, milliseconds, seeds per second, the rate of the BEAM there
  awk -v OFS=, -v e="$1" -v n="$2" -v s="$3" -v ms="$4" -v r="$5" -v b="$6" \
    'BEGIN { print e, n, s, ms / 1000, sprintf("%.2f", r), sprintf("%.1f", r * 1.584), sprintf("%.0f", r / b) }'
}
echo "engine,node,seeds,seconds,seeds_per_second,million_soul_steps_per_second,times_the_beam"
declare -A beam native
for node in here ${host:+there}; do
  name=$([[ $node == here ]] && uname -n || echo "$host")
  ms=$(median "$work/beam.$node"); beam[$node]=$(rate 32 "$ms")
  row beam "$name" 32 "$ms" "${beam[$node]}" "${beam[$node]}"
  ms=$(median "$work/native.$node"); native[$node]=$(rate 160 "$ms")
  row native "$name" 160 "$ms" "${native[$node]}" "${beam[$node]}"
done
[[ -n $host ]] || exit 0

share=$(awk -v a="${native[here]}" -v b="${native[there]}" 'BEGIN { printf "%d", 160 * a / (a + b) + 0.5 }')
loop="for _ in \$(seq $rounds); do ./viva_inheritance --seconds=1800"
start=$EPOCHREALTIME
ssh "$host" "cd '$remote' && $loop --first-seed=$((9500 + share)) --seeds=$((160 - share)) > out || exit 1; done; cat out" > "$work/b" &
(cd "$work" && eval "$loop --first-seed=9500 --seeds=$share > a || exit 1; done")
wait $!
end=$EPOCHREALTIME
ms=$(((${end/[.,]/} - ${start/[.,]/}) / 1000))
# Together, the rows must be the ones of a single node.
rows() { grep -hv -e ^viva_inheritance -e ^end "$@" | sha256sum; }
"$work/viva_inheritance" --first-seed=9500 --seeds=160 --seconds=1800 > "$work/whole"
[[ $(rows "$work/a" "$work/b") == "$(rows "$work/whole")" ]] || { echo "cluster: not the values of one node" >&2; exit 1; }
both=$(awk -v a="${beam[here]}" -v b="${beam[there]}" 'BEGIN { print a + b }')
row "beam (sum)" cluster - 0 "$both" "$both"
row native cluster $((160 * rounds)) "$ms" "$(rate $((160 * rounds)) "$ms")" "$both"
