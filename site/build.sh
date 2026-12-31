#!/usr/bin/env bash
# Assemble the public site: site/build.sh [output folder]. Run `gleam docs build` first.
# Needs Gleam, Python 3, jq and Node (npx runs a pinned esbuild).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
out=${1:-dist}
esbuild=esbuild@0.27.0

if [[ -e $out ]]; then
  echo "site/build.sh: $out already exists, remove it first" >&2
  exit 1
fi

mkdir -p "$out"
cp site/_config.yml site/legacy-paths.json "$out/"
cp -r site/assets docs experiments "$out/"
cp -r build/dev/docs/viva "$out/viva"

# The creature on the home page: the real soul, compiled to JavaScript.
(cd site/live && gleam build)
echo 'export { new$, second, carry, feed, hurt, next_life, look } from "./site/live/build/dev/javascript/viva_live/viva_live.mjs";' |
  npx --yes "$esbuild" --bundle --minify --format=esm --log-level=warning --outfile="$out/assets/soul.js"

python3 site/assemble.py "$out"

# Old addresses keep serving the file that moved.
jq -r 'to_entries[] | [.key, .value] | @tsv' site/legacy-paths.json |
  while IFS=$'\t' read -r old new; do
    mkdir -p "$out/$(dirname "$old")"
    cp "$out/$new" "$out/$old"
  done

test -f "$out/index.html"
test -f "$out/viva/index.html"
test -s "$out/assets/soul.js"
