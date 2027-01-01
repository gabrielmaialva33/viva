#!/usr/bin/env bash
# Build site/live and bundle a part of it for the browser: site/live/bundle.sh <soul|lab> <output file>.
# Needs Gleam and Node (npx runs a pinned esbuild).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
js=./site/live/build/dev/javascript
case $1 in
  # The creature on the home page and the village: the real soul, compiled to JavaScript.
  soul) source="export { new\$, second, carry, feed, hurt, next_life, look, places } from \"$js/viva_live/viva_live.mjs\";" ;;
  # The experiments, for the figures inside the reports.
  lab) source="export * from \"$js/viva_live/viva_lab.mjs\"; export { toList as list } from \"$js/viva_live/gleam.mjs\";" ;;
  *) echo "site/live/bundle.sh: soul or lab, not $1" >&2 && exit 1 ;;
esac
(cd site/live && gleam build)
no_node=()
for name in fs path process crypto os url child_process buffer worker_threads; do no_node+=("--alias:node:$name=./site/live/no-node.cjs"); done
echo "$source" | npx --yes esbuild@0.27.0 --bundle --minify --format=esm --log-level=error "${no_node[@]}" --outfile="$2"
