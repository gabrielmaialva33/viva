#!/bin/sh
# shard.sh <first seed> <seeds>: per-seed rows of the inheritance experiment, on this node, from this bundle only.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
sha256sum --quiet -c MANIFEST >&2
exec env -i HOME=/nonexistent PATH=/usr/bin LANG=C.UTF-8 ERL_ROOTDIR="$here/otp" "$here/otp/bin/erl" -noshell \
  -pa "$here"/app/*/ebin -eval "'viva@@main':run(viva)" -extra inheritance --seeds="$2" --first-seed="$1" --per-seed
