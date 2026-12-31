//// One run of the NEAT trainer (QD v6) with its own settings. Prints the log and the final archive.

import gleam/dict
import gleam/float
import gleam/int
import gleam/io
import gleam/list
import viva/billiards/sinuca_qd_v6 as qd

pub fn main() {
  let #(grid, _, _, _) = qd.train(100, qd.default_qd_config())
  use #(#(x, y), cell) <- list.each(dict.to_list(grid.cells))
  io.println(
    "CSV "
    <> int.to_string(x)
    <> ","
    <> int.to_string(y)
    <> ","
    <> float.to_string(cell.fitness),
  )
}
