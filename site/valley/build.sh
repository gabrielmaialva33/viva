#!/usr/bin/env bash
# Put the prototype of the valley in a folder of its own: site/valley/build.sh [output folder]. Needs Gleam and Node.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
out=${1:-build/valley}
mkdir -p "$out/assets/fonts" "$out/valley"
cp site/valley/*.{html,css,js,png,webmanifest} "$out/valley/"
cp -r site/valley/{2x,3x,score} "$out/valley/"
cp -r site/assets/village site/assets/valley site/assets/game site/assets/places.js site/assets/sprites.js "$out/assets/"
cp site/assets/fonts/{pixelify-sans,bricolage-grotesque}.woff2 "$out/assets/fonts/"
# The soul of the site, and also the classes it is made of: a saved soul needs them to come back (see memory.js).
js=./site/live/build/dev/javascript/viva_live
no_node=()
for name in fs path process crypto os url child_process buffer worker_threads; do no_node+=("--alias:node:$name=./site/live/no-node.cjs"); done
pack() { npx --yes esbuild@0.27.0 --format=esm --log-level=error "$@"; }
(cd site/live && gleam build)
soul=$(echo "export { new\$, second, carry, feed, comfort, scare, hurt, next_life, look, places } from \"$js/viva_live.mjs\";" | pack --bundle "${no_node[@]}")
shapes=$(grep -oP '^var \K[\w$]+(?= = class)' <<<"$soul" | paste -sd,)
printf '%s\nexport const SHAPES = { %s };\n' "$soul" "$shapes" | pack --minify >"$out/assets/soul.js"
