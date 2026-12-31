//// Decimal text shared by the soul, memory and bardo reports.

import gleam/float
import gleam/int

/// Rounds to two decimal places and prints the shortest form: `0.456` gives
/// `"0.46"`, `0.5` gives `"0.5"` (no zero padding) and `-0.001` gives `"0.0"`.
@internal
pub fn round2_to_string(f: Float) -> String {
  let rounded =
    float.round(f *. 100.0) |> int.to_float() |> fn(x) { x /. 100.0 }
  float.to_string(rounded)
}
