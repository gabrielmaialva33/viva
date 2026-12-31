//// Seeds and baseline for the fixed-network trainer (QD v10). Prints CSV.

import gleam/dict
import gleam/float
import gleam/int
import gleam/io
import gleam/list
import qd_v10 as qd

pub fn main() {
  use seed <- list.each([42, 1, 2, 3, 4, 5, 6, 7, 8, 9])
  run("published", 0.3, 5000, seed, 300)
  run("without_nes", 0.0, 5000, seed, 300)
  run("distinct_random", 0.0, 100_000, seed, 300)
}

fn run(
  name: String,
  nes_ratio: Float,
  seed_stride: Int,
  seed: Int,
  generations: Int,
) {
  let config =
    qd.QDConfig(
      ..qd.default_config(),
      gradient_phase_ratio: nes_ratio,
      log_interval: 1_000_000,
      seed_stride:,
    )
  let #(archive, best, coverage, score) = qd.train(generations, config, seed)
  io.println(
    "CSV "
    <> name
    <> ","
    <> int.to_string(seed)
    <> ","
    <> int.to_string(generations)
    <> ","
    <> int.to_string(qd.evaluations(generations, config, seed))
    <> ","
    <> int.to_string(dict.size(archive.cells))
    <> ","
    <> float.to_string(float.to_precision(coverage, 2))
    <> ","
    <> float.to_string(float.to_precision(best, 2))
    <> ","
    <> float.to_string(float.to_precision(score, 2)),
  )
}
