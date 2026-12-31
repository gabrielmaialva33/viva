#!/bin/sh
# node.sh <run folder> <first seed>...: shards of 32 seeds, one after the other, each written with its evidence.
set -eu
here=$(cd "$(dirname "$0")" && pwd); out="$here/../$1"; size=$2; shift 2; mkdir -p "$out"
for first in "$@"; do
  start=$(date +%s)
  "$here/shard.sh" "$first" "$size" > "$out/$first.csv" 2> "$out/$first.err"
  echo "$first,$size,$(uname -n),$start,$(date +%s),$(sha256sum < "$out/$first.csv" | cut -d' ' -f1),$(sha256sum < "$here/MANIFEST" | cut -d' ' -f1)"
done
