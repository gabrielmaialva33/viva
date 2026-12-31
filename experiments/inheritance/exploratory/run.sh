#!/usr/bin/env bash
# EXPLORATORY run. Prints the summary, or every seed with --per-seed. Under two minutes on 24 cores.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
exec gleam run -- inheritance --seeds=160 --first-seed=9500 "$@"
