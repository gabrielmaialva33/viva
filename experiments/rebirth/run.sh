#!/usr/bin/env bash
# Prints the CSV to stdout. About a minute on 24 cores.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec gleam run -- lives --seeds=160 --first-seed=301
