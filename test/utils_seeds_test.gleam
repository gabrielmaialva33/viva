import gleam/list
import viva/infra/cli
import viva/utils/seeds.{last_of_group, last_of_soul}

const edge = 9_007_199_254_740_991

pub fn a_good_seed_is_never_changed_test() {
  use last <- list.each([last_of_soul, last_of_group])
  use seed <- list.each([0, 1, -1, 42, 20_000_000, last - 1, last, -last])
  assert seeds.fit(seed, 1, last)
  assert seeds.bring_within(seed, last) == seed
}

pub fn any_other_number_becomes_a_good_seed_test() {
  use last <- list.each([last_of_soul, last_of_group])
  use seed <- list.each([last + 1, -1 - last, edge, -edge, edge * 1_000_000])
  assert !seeds.fit(seed, 1, last)
  let inside = seeds.bring_within(seed, last)
  assert seeds.fit(inside, 1, last)
  assert seeds.bring_within(inside, last) == inside
}

/// Everything that is added to the farthest seed fits in a double too: the
/// streams of the experiments, and as many lives as 32 bits can count.
pub fn derived_seeds_stay_exact_test() {
  let lives = 4_294_967_296 * 1_000_000
  assert last_of_soul + lives + 500 <= edge
  // `strangers_apart` of the resonance experiment is the largest step to
  // another group, and the trauma protocol adds half a million.
  let farthest = last_of_group + 2_000_000 + 500_000
  assert farthest * 1000 + 1000 + lives <= edge
}

pub fn a_range_needs_both_ends_test() {
  assert seeds.fit(last_of_group - 3, 4, last_of_group)
  assert !seeds.fit(last_of_group - 3, 5, last_of_group)
  assert !seeds.fit(-1 - last_of_group, 2, last_of_group)
}

/// `--first-seed` and `--seeds`, before any experiment starts.
pub fn the_command_line_refuses_a_bad_range_test() {
  assert cli.within_range(Ok(1), Ok(4)) == Ok(1)
  assert cli.within_range(Ok(last_of_group), Ok(1)) == Ok(last_of_group)
  assert cli.within_range(Ok(last_of_group), Ok(2)) == Error(Nil)
  assert cli.within_range(Error(Nil), Ok(2)) == Error(Nil)
}
