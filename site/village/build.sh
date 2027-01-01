#!/usr/bin/env bash
# Put the playable village in a folder of its own, ready for any web server: site/village/build.sh [output folder].
# It is not part of the public site. Needs Gleam and Node.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
out=${1:-build/village}
mkdir -p "$out/assets" "$out/village"
cp site/village/play.html site/village/play.css site/village/play.js site/village/words.js "$out/village/"
cp -r site/assets/village site/assets/game site/assets/places.js "$out/assets/"
site/live/bundle.sh soul "$out/assets/soul.js"
