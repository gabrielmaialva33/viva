#!/usr/bin/env bash
# Reruns the archived VIVA-QD trainers from the git history and prints CSV.
#
#   run.sh fixed        QD v10, ten seeds, three conditions   needs priv/viva_burn.so (make burn)
#   run.sh throughput   episodes per second, 32 and 1 threads  needs priv/viva_burn.so (make burn)
#   run.sh neat         QD v6, seed 42, 100 generations        needs priv/native/libviva_jolt.so (make jolt)
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
what=${1:?fixed, throughput or neat}
work=$(mktemp -d "${TMPDIR:-/tmp}/viva-qd.XXXXXX")
trap 'rm -rf "$work"' EXIT
git clone -q "$repo" "$work/viva"
cd "$work/viva"

run() {
  if gleam run -m "$1" >"$work/log" 2>&1; then
    sed -n 's/^CSV //p' "$work/log"
  else
    tail -30 "$work/log" >&2
    exit 1
  fi
}

if [ "$what" = neat ]; then
  git checkout -q 75ee4b6
  mkdir -p priv/native
  cp "$repo/priv/native/libviva_jolt.so" priv/native/
  # These do not compile at that commit, and the trainer does not use them.
  rm src/viva/neural/holoneat.gleam src/ffi/viva_glands_native.erl src/viva_gpu_ffi.erl
  python3 "$here/patch.py" neat src/viva/billiards/sinuca_qd_v6.gleam
  cp "$here/neat_run.gleam" "$here/par_ffi.erl" src/
  echo "hit_angle_cell,scatter_cell,fitness"
  run neat_run
  grep '^Gen ' "$work/log" >&2
  exit
fi

mkdir -p priv
cp "$repo/priv/viva_burn.so" priv/
git show ac23d77^:src/viva/embodied/billiards/sinuca_qd_v10.gleam > src/qd_v10.gleam
python3 "$here/patch.py" fixed src/qd_v10.gleam
cp "$here/fixed_net.gleam" "$here/throughput.gleam" src/
if [ "$what" = fixed ]; then
  echo "condition,seed,generations,evaluations,cells,coverage,best,qd_score"
  run fixed_net
else
  echo "threads,batch,trial,episodes_per_second"
  for threads in 32 1; do RAYON_NUM_THREADS=$threads run throughput | sed "s/^/$threads,/"; done
fi
