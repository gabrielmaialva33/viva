//// Positional list access shared across modules.
////
//// Two behaviours exist for a negative index, and callers rely on both:
////
//// - `list_at` and the helpers built on it read the first element, because
////   `list.drop` ignores a negative count.
//// - `strict_list_at` finds nothing.

import gleam/list
import gleam/option.{type Option, None}
import gleam/result

/// Element at `index`. A negative index reads the first element.
@internal
pub fn list_at(items: List(a), index: Int) -> Result(a, Nil) {
  items
  |> list.drop(index)
  |> list.first
}

/// `list_at` as an `Option`. A negative index reads the first element.
@internal
pub fn list_at_option(items: List(a), index: Int) -> Option(a) {
  list_at(items, index) |> option.from_result
}

/// `list_at`, or `default` past the end. A negative index reads the first
/// element; it falls back only when the list is empty.
@internal
pub fn list_at_or(items: List(a), index: Int, default: a) -> a {
  list_at(items, index) |> result.unwrap(default)
}

/// `list_at_or` with a `0.0` fallback.
@internal
pub fn list_at_float(items: List(Float), index: Int) -> Float {
  list_at_or(items, index, 0.0)
}

/// `list_at_or` with a `0` fallback.
@internal
pub fn list_at_int(items: List(Int), index: Int) -> Int {
  list_at_or(items, index, 0)
}

/// `list_at_or` with a `False` fallback.
@internal
pub fn list_at_bool(items: List(Bool), index: Int) -> Bool {
  list_at_or(items, index, False)
}

/// Element at `index`, or `None` when it is negative or past the end.
@internal
pub fn strict_list_at(items: List(a), index: Int) -> Option(a) {
  case index < 0 {
    True -> None
    False -> list_at_option(items, index)
  }
}
