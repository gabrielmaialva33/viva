#!/usr/bin/env bash
# Prints the CSV to stdout. About a minute on 24 cores.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec gleam run -- healing --seeds=40 --first-seed=201
