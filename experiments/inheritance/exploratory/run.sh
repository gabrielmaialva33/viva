#!/usr/bin/env bash
# EXPLORATORY run. Prints the summary, or every seed with --per-seed. Under two minutes on 24 cores.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
gleam build >&2 # the first build writes warnings to stdout, which would end up in the CSV
exec gleam run -- inheritance --seeds=160 --first-seed=9500 "$@"
