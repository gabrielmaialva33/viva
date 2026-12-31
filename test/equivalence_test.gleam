import gleam/float
import gleam/list
import viva/experiments/equivalence.{InvalidMargin, NoVariance, TooFewSeeds}

fn close(a: Float, b: Float, tolerance: Float) -> Bool {
  float.absolute_value(a -. b) <. tolerance
}

/// Upper quantiles of Student's t from printed tables, odd and even degrees.
pub fn the_tail_matches_the_tables_test() {
  use #(freedom, five_percent, half_percent) <- list.each([
    #(1, 6.313752, 63.656741),
    #(2, 2.919986, 9.924843),
    #(3, 2.353363, 5.840909),
    #(4, 2.131847, 4.604095),
    #(9, 1.833113, 3.249836),
    #(10, 1.812461, 3.169273),
    #(30, 1.697261, 2.749996),
    #(159, 1.654494, 2.607103),
  ])
  assert close(equivalence.upper_tail(five_percent, freedom), 0.05, 1.0e-6)
  assert close(equivalence.upper_tail(half_percent, freedom), 0.005, 1.0e-6)
  assert equivalence.upper_tail(0.0, freedom) == 0.5
  assert close(
    equivalence.upper_tail(0.0 -. five_percent, freedom),
    0.95,
    1.0e-6,
  )
}

/// Mean 0.1 and standard error sqrt(2.5 / 5): 90% interval 0.1 -+ 1.507443.
pub fn the_verdict_is_the_interval_inside_the_margin_test() {
  let values = [-1.9, -0.9, 0.1, 1.1, 2.1]
  let assert Ok(wide) = equivalence.paired_tost(values, 1.61)
  let assert Ok(narrow) = equivalence.paired_tost(values, 1.6)
  assert wide.seeds == 5
  assert close(wide.mean, 0.1, 1.0e-12)
  assert close(wide.low, -1.407443, 1.0e-6)
  assert close(wide.high, 1.607443, 1.0e-6)
  assert wide.equivalent && wide.p_value <. 0.05
  assert !narrow.equivalent && narrow.p_value >. 0.05
}

/// No difference on average is not enough: the seeds must agree on it.
pub fn a_noisy_tie_is_not_equivalence_test() {
  let assert Ok(noisy) = equivalence.paired_tost([-3.0, 3.0, -2.0, 2.0], 0.5)
  assert noisy.mean == 0.0
  assert !noisy.equivalent
}

pub fn a_real_difference_is_not_equivalence_test() {
  let shifted = [0.99, 1.0, 1.01, 1.0]
  let assert Ok(above) = equivalence.paired_tost(shifted, 0.5)
  let assert Ok(below) =
    equivalence.paired_tost(list.map(shifted, float.negate), 0.5)
  assert !above.equivalent && !below.equivalent
  assert above.p_value >. 0.99 && below.p_value >. 0.99
}

pub fn no_verdict_without_the_means_to_give_one_test() {
  assert equivalence.paired_tost([0.1, 0.2], 0.0) == Error(InvalidMargin)
  assert equivalence.paired_tost([0.1, 0.2], -1.0) == Error(InvalidMargin)
  assert equivalence.paired_tost([], 1.0) == Error(TooFewSeeds)
  assert equivalence.paired_tost([0.0], 1.0) == Error(TooFewSeeds)
  assert equivalence.paired_tost([0.0, 0.0, 0.0], 1.0) == Error(NoVariance)
  // The same difference of shares, apart from rounding.
  let rounded = [
    800.0 /. 4800.0 -. 704.0 /. 4800.0,
    803.0 /. 4800.0 -. 707.0 /. 4800.0,
  ]
  assert list.length(list.unique(rounded)) == 2
  assert equivalence.paired_tost(rounded, 0.05) == Error(NoVariance)
}
