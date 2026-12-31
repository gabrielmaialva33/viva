#!/usr/bin/env bash
# Assemble the public site: site/build.sh [output folder]. Run `gleam docs build` first.
# Needs Gleam, Python 3, jq, Node (npx runs a pinned esbuild) and Rust with the wasm32-unknown-unknown target.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
out=${1:-dist}
esbuild=esbuild@0.27.0

if [[ -e $out ]]; then
  echo "site/build.sh: $out already exists, remove it first" >&2
  exit 1
fi

mkdir -p "$out"
cp site/_config.yml site/legacy-paths.json site/404.html site/sw.js "$out/"
cp -r site/assets docs experiments "$out/"
cp -r build/dev/docs/viva "$out/viva"

# The creature on the home page: the real soul, compiled to JavaScript.
(cd site/live && gleam build)
no_node=()
for name in fs path process crypto os url child_process buffer worker_threads; do no_node+=("--alias:node:$name=./site/live/no-node.cjs"); done
bundle() { npx --yes "$esbuild" --bundle --minify --format=esm --log-level=error "${no_node[@]}" --outfile="$out/assets/$1"; }
js=./site/live/build/dev/javascript
echo "export { new\$, second, carry, feed, hurt, next_life, look } from \"$js/viva_live/viva_live.mjs\";" | bundle soul.js
# The experiments, for the figures inside the reports.
echo "export * from \"$js/viva_live/viva_lab.mjs\"; export { toList as list } from \"$js/viva_live/gleam.mjs\";" | bundle lab.js

# The same step in Rust: up to thousands of souls at once. site/kernel/test/parity.mjs proves it gives the same numbers.
cargo build --quiet --release --locked --target wasm32-unknown-unknown --manifest-path site/kernel/Cargo.toml
cp site/kernel/target/wasm32-unknown-unknown/release/viva_kernel.wasm "$out/assets/kernel.wasm"
cp site/kernel/kernel.mjs "$out/assets/"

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
test -s "$out/assets/lab.js"
test -s "$out/assets/kernel.wasm"
