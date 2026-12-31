#!/usr/bin/env bash
# Prints the CSV to stdout. About 30 s on 24 cores.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec gleam run -- modules --seeds=20 --seconds=1800 --souls=8 --first-seed=1
