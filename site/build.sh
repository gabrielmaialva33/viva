#!/usr/bin/env bash
# Assemble the public site: site/build.sh [output folder]. Run `gleam docs build` first.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
out=${1:-dist}

if [[ -e $out ]]; then
  echo "site/build.sh: $out already exists, remove it first" >&2
  exit 1
fi

mkdir -p "$out"
cp site/index.html site/reader.html site/_config.yml site/legacy-paths.json "$out/"
cp -r docs experiments "$out/"
cp -r build/dev/docs/viva "$out/viva"

# Old addresses keep serving the file that moved.
jq -r 'to_entries[] | [.key, .value] | @tsv' site/legacy-paths.json |
  while IFS=$'\t' read -r old new; do
    mkdir -p "$out/$(dirname "$old")"
    cp "$out/$new" "$out/$old"
  done

test -f "$out/index.html"
test -f "$out/viva/index.html"
