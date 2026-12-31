import gleam/int

/// Draw a deterministic value in [0.0, 1.0) from a benchmark seed.
pub fn draw(seed: Int) -> Float {
  let s = int.absolute_value(seed) + 1
  let x = int.bitwise_exclusive_or(s, int.bitwise_shift_left(s, 13))
  let x = int.bitwise_exclusive_or(x, int.bitwise_shift_right(x, 17))
  let x = int.bitwise_exclusive_or(x, int.bitwise_shift_left(x, 5))
  let x = int.absolute_value(x) % 1_000_000
  int.to_float(x) /. 1_000_000.0
}
