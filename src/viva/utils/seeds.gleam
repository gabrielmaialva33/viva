//// Which seeds are good: one rule for Gleam, JavaScript and Rust.
////
//// JavaScript and Rust keep a seed in a double, which is exact only up to
//// 2^53. Above it two seeds can become the same life. A seed also grows: a
//// group of souls makes `seed * 1000 + ...`, and each life adds 1_000_000. So
//// a seed is a whole number, from zero no farther than the limit of its door.
//// Both limits leave room for 2^32 lives.
////
//// A door that can answer with an error refuses the others: the command line,
//// `site/kernel/kernel.mjs` and `native/viva_inheritance`. A door that can only
//// answer with a life brings them into range. `site/kernel/src/lib.rs` and
//// `kernel.mjs` have the same numbers.

/// Farthest seed of one soul: 2^52.
pub const last_of_soul: Int = 4_503_599_627_370_496

/// Farthest seed of a group of souls, as in the experiments: 2^42.
pub const last_of_group: Int = 4_398_046_511_104

/// Whether `count` seeds from `first` on are all good.
pub fn fit(first: Int, count: Int, last: Int) -> Bool {
  first >= 0 - last && first + count - 1 <= last
}

/// The same seed when it is good. Any other number becomes a good one, always
/// the same. JavaScript can also send fractions, which are cut, and NaN or an
/// infinity, which become zero.
pub fn bring_within(seed: Int, last: Int) -> Int {
  let part = seed % 1
  case part == 0 && fit(seed, 1, last) {
    True -> seed
    False -> {
      let inside = { seed - part } % { last + 1 }
      case fit(inside, 1, last) {
        True -> inside
        False -> 0
      }
    }
  }
}
