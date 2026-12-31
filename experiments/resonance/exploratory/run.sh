#!/usr/bin/env bash
# EXPLORATORY run. Prints the summary, or every seed with --per-seed. About four minutes on 24 cores.
# Another strength of the graded rule: run.sh --gain=0.1
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
gleam build >&2 # the first build writes warnings to stdout, which would end up in the CSV
exec gleam run -- resonance --seeds=160 --first-seed=20200 "$@"
