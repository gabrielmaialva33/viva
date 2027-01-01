#!/usr/bin/env bash
# Build site/live and bundle a part of it for the browser: site/live/bundle.sh <soul|lab> <output file>.
# Needs Gleam and Node (npx runs a pinned esbuild).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
js=./site/live/build/dev/javascript
case $1 in
  # The creature on the home page, the village and the valley: the real soul, compiled to JavaScript.
  soul) names="new\$, second, carry, feed, comfort, scare, hurt, next_life, look, places"
    source="export { $names } from \"$js/viva_live/viva_live.mjs\";" ;;
  # The experiments, for the figures inside the reports.
  lab) source="export * from \"$js/viva_live/viva_lab.mjs\"; export { toList as list } from \"$js/viva_live/gleam.mjs\";" ;;
  *) echo "site/live/bundle.sh: soul or lab, not $1" >&2 && exit 1 ;;
esac
(cd site/live && gleam build)
no_node=()
for name in fs path process crypto os url child_process buffer worker_threads; do no_node+=("--alias:node:$name=./site/live/no-node.cjs"); done
pack() { npx --yes esbuild@0.27.0 --format=esm --log-level=error "$@"; }
if [[ $1 == lab ]]; then
  echo "$source" | pack --bundle --minify "${no_node[@]}" --outfile="$2"
  exit
fi
# The soul also gives the classes it is made of: a saved one needs them to come back (site/assets/valley/memory.js).
soul=$(echo "$source" | pack --bundle "${no_node[@]}")
shapes=$(sed -nE 's/^var ([A-Za-z0-9_$]+) = class.*/\1/p' <<<"$soul" | paste -sd, -)
printf '%s\nexport const SHAPES = { %s };\n' "$soul" "$shapes" | pack --minify >"$2"
