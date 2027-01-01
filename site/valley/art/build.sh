#!/usr/bin/env bash
# Render the things of the valley and pack them: site/valley/art/build.sh [name...]. Needs Blender 5 and uv.
# With names, reuse the other cached renders. VALLEY_DENSITY=2 or 3 for the finer sheets.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export VALLEY_DENSITY=${VALLEY_DENSITY:-1}
case "$VALLEY_DENSITY" in
  1) suffix= ;;
  2|3) suffix="/${VALLEY_DENSITY}x" ;;
  *) exit 2 ;;
esac
renders=${VALLEY_RENDERS:-build/valley-art}$suffix
out=${VALLEY_OUTPUT:-site/valley$suffix}
mkdir -p "$renders" "$out"
blender -b --factory-startup --python-exit-code 1 -P site/valley/art/models.py -- "$renders" "$@" >"$renders/log" 2>&1 || { tail -15 "$renders/log" >&2; exit 1; }
python=("${VALLEY_PYTHON:-python}")
if [[ -z ${VALLEY_PYTHON:-} ]]; then python=(uv run --quiet --no-project); fi
"${python[@]}" site/valley/art/pack.py "$renders" "$out/art.png" "$out/art.js"
