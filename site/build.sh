#!/usr/bin/env bash
# Assemble the public site: site/build.sh [output folder]. Run `gleam docs build` first.
# Needs Gleam, Python 3, jq, Node (npx runs a pinned esbuild) and Rust with the wasm32-unknown-unknown target.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
out=${1:-dist}

if [[ -e $out ]]; then
  echo "site/build.sh: $out already exists, remove it first" >&2
  exit 1
fi

mkdir -p "$out"
cp site/legacy-paths.json site/404.html site/sw.js "$out/"
cp -r site/assets docs experiments "$out/"
rm "$out"/assets/village/{village,sky,ahead,story}.js # the match is not public yet: site/village/build.sh

# The valley, at /valley/. It uses the rest of the rules of the village.
cp -r site/valley "$out/valley"
rm -r "$out"/valley/{art,build.sh,*.md}
cp -r build/dev/docs/viva "$out/viva"

# The soul and the experiments, compiled to JavaScript.
site/live/bundle.sh soul "$out/assets/soul.js"
site/live/bundle.sh lab "$out/assets/lab.js"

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
# Every module that the valley imports is there.
npx --yes esbuild@0.27.0 --bundle --format=esm --log-level=error "$out/valley/play.js" --outfile=/dev/null
