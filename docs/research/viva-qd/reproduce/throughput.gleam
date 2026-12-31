//// Episodes per second through the NIF (network + three shots), marshalling included. Prints CSV.

import gleam/float
import gleam/int
import gleam/io
import gleam/list
import qd_v10 as qd
import viva/lifecycle/burn_physics

pub fn main() {
  use batch <- list.each([100, 500, 1000, 2000, 4800, 8000])
  let weights = qd.random_population(batch, 867, 42)
  let run = fn() {
    burn_physics.evaluate_episodes(weights, [8, 32, 16, 3], 3, 200)
  }
  let _ = run()
  let repeats = int.max(5, 40_000 / batch)
  use trial <- list.each([1, 2, 3, 4, 5])
  let start = now_us(Microsecond)
  repeat(repeats, run)
  let elapsed = int.to_float(now_us(Microsecond) - start) /. 1_000_000.0
  let rate = int.to_float(batch * repeats) /. elapsed
  io.println(
    "CSV "
    <> int.to_string(batch)
    <> ","
    <> int.to_string(trial)
    <> ","
    <> int.to_string(float.round(rate)),
  )
}

fn repeat(times: Int, run: fn() -> a) -> Nil {
  case times {
    0 -> Nil
    _ -> {
      let _ = run()
      repeat(times - 1, run)
    }
  }
}

type Unit {
  Microsecond
}

@external(erlang, "erlang", "monotonic_time")
fn now_us(unit: Unit) -> Int
