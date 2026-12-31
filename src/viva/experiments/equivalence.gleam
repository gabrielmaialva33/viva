//// Are two conditions the same, up to a margin? Paired TOST: two one-sided
//// Student t tests over one difference per seed.
////
//// The null hypothesis is that the true difference is at least the margin, so
//// a small sample or a noisy one is never evidence of equality. The margin is
//// a scientific choice: fix it, and the seeds, before looking at the data.

import gleam/float
import gleam/int
import gleam/list
import gleam/order
import gleam/result
import viva/experiments/module_ablation
import viva_math/complex

/// Each one-sided test uses this level, which matches a 90% interval.
pub const alpha = 0.05

/// Equal shares can differ by this much after a subtraction.
const rounding = 1.0e-12

/// The outcome of an equivalence test.
pub type Equivalence {
  Equivalence(
    seeds: Int,
    margin: Float,
    mean: Float,
    /// Standard error of the mean
    error: Float,
    /// Bounds of the 90% interval
    low: Float,
    high: Float,
    /// The larger of the two one-sided p-values
    p_value: Float,
    /// The whole interval lies strictly inside the margin
    equivalent: Bool,
  )
}

/// Why the data allow no verdict.
pub type Undecided {
  /// The margin must be positive.
  InvalidMargin
  /// One difference says nothing about their spread.
  TooFewSeeds
  /// Every seed gave the same difference, so there is no error to test with.
  NoVariance
}

/// Test whether the mean of `differences` lies within `margin` of zero.
pub fn paired_tost(
  differences: List(Float),
  margin: Float,
) -> Result(Equivalence, Undecided) {
  let seeds = list.length(differences)
  case margin >. 0.0, seeds < 2, spread(differences) <. rounding {
    False, _, _ -> Error(InvalidMargin)
    True, True, _ -> Error(TooFewSeeds)
    True, False, True -> Error(NoVariance)
    True, False, False -> {
      let #(mean, error) = module_ablation.mean_and_error(differences)
      let freedom = seeds - 1
      let reach = critical(freedom) *. error
      let p_value =
        float.max(
          upper_tail({ mean +. margin } /. error, freedom),
          upper_tail({ margin -. mean } /. error, freedom),
        )
      Ok(Equivalence(
        seeds: seeds,
        margin: margin,
        mean: mean,
        error: error,
        low: mean -. reach,
        high: mean +. reach,
        p_value: p_value,
        equivalent: p_value <. alpha,
      ))
    }
  }
}

fn spread(values: List(Float)) -> Float {
  let highest = list.max(values, float.compare) |> result.unwrap(0.0)
  let lowest = list.max(values, order.reverse(float.compare))
  highest -. result.unwrap(lowest, 0.0)
}

/// P(T > t) for Student's t with a whole number of degrees of freedom, by the
/// finite series of Abramowitz & Stegun 26.7.3 and 26.7.4.
pub fn upper_tail(t: Float, freedom: Int) -> Float {
  let n = int.to_float(freedom)
  let cos2 = n /. { n +. t *. t }
  let sin = t /. root(n +. t *. t)
  let central = case freedom % 2 {
    0 -> sin *. series(1.0, 1, freedom / 2 - 1, cos2, 0.0)
    _ -> {
      let angle = complex.phase(complex.Complex(re: root(n), im: t))
      let half_pi = complex.phase(complex.i())
      let sum = series(root(cos2), 2, { freedom - 1 } / 2 - 1, cos2, 0.0)
      { angle +. sin *. sum } /. half_pi
    }
  }
  float.clamp({ 1.0 -. central } /. 2.0, 0.0, 1.0)
}

/// Add `term` and `left` more terms, each the previous one times
/// k / (k + 1) * cos2, with k growing by two.
fn series(term: Float, k: Int, left: Int, cos2: Float, sum: Float) -> Float {
  case left < 0 {
    True -> sum
    False -> {
      let next = term *. cos2 *. int.to_float(k) /. int.to_float(k + 1)
      series(next, k + 2, left - 1, cos2, sum +. term)
    }
  }
}

/// The t that leaves `alpha` above it, by bisection.
fn critical(freedom: Int) -> Float {
  bisect(0.0, 10.0, 60, freedom)
}

fn bisect(low: Float, high: Float, steps: Int, freedom: Int) -> Float {
  let middle = { low +. high } /. 2.0
  case steps, upper_tail(middle, freedom) >. alpha {
    0, _ -> middle
    _, True -> bisect(middle, high, steps - 1, freedom)
    _, False -> bisect(low, middle, steps - 1, freedom)
  }
}

fn root(x: Float) -> Float {
  float.square_root(x) |> result.unwrap(0.0)
}
