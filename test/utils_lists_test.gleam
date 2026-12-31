//// Edge cases of the shared list access. A negative index is the one place
//// where the two families differ, and callers keep the behaviour they had.

import gleam/option.{None, Some}
import viva/infra/environments/environment
import viva/neural/named_tensor_core
import viva/utils/lists

pub fn list_at_reads_every_position_test() {
  assert lists.list_at(["a", "b", "c"], 0) == Ok("a")
  assert lists.list_at(["a", "b", "c"], 1) == Ok("b")
  assert lists.list_at(["a", "b", "c"], 2) == Ok("c")
}

pub fn list_at_past_the_end_is_an_error_test() {
  assert lists.list_at(["a", "b", "c"], 3) == Error(Nil)
  assert lists.list_at(["a", "b", "c"], 1000) == Error(Nil)
  assert lists.list_at([], 0) == Error(Nil)
}

pub fn list_at_negative_index_reads_the_first_element_test() {
  assert lists.list_at(["a", "b", "c"], -1) == Ok("a")
  assert lists.list_at(["a", "b", "c"], -1000) == Ok("a")
  assert lists.list_at([], -1) == Error(Nil)
}

pub fn list_at_option_matches_list_at_test() {
  assert lists.list_at_option([10, 20], 1) == Some(20)
  assert lists.list_at_option([10, 20], 2) == None
  assert lists.list_at_option([10, 20], -1) == Some(10)
  assert lists.list_at_option([], -1) == None
}

pub fn strict_list_at_negative_index_finds_nothing_test() {
  assert lists.strict_list_at([10, 20], -1) == None
  assert lists.strict_list_at([10, 20], -1000) == None
  assert lists.strict_list_at([], -1) == None
}

pub fn strict_list_at_non_negative_index_test() {
  assert lists.strict_list_at([10, 20], 0) == Some(10)
  assert lists.strict_list_at([10, 20], 1) == Some(20)
  assert lists.strict_list_at([10, 20], 2) == None
  assert lists.strict_list_at([], 0) == None
}

pub fn list_at_or_falls_back_only_when_nothing_is_there_test() {
  assert lists.list_at_or([1.5, 2.5], 1, 9.0) == 2.5
  assert lists.list_at_or([1.5, 2.5], 2, 9.0) == 9.0
  assert lists.list_at_or([1.5, 2.5], -1, 9.0) == 1.5
  assert lists.list_at_or([], -1, 9.0) == 9.0
}

pub fn typed_fallbacks_test() {
  assert lists.list_at_float([1.5], 1) == 0.0
  assert lists.list_at_float([1.5], -1) == 1.5
  assert lists.list_at_int([7], 1) == 0
  assert lists.list_at_int([7], -1) == 7
  assert lists.list_at_bool([True], 1) == False
  assert lists.list_at_bool([True], -1) == True
}

/// Public functions built on the shared helper keep their contract.
pub fn public_accessors_keep_their_negative_index_test() {
  assert named_tensor_core.list_at([1, 2], 1) == Ok(2)
  assert named_tensor_core.list_at([1, 2], 2) == Error(Nil)
  assert named_tensor_core.list_at([1, 2], -1) == Ok(1)

  let obs = environment.Observation(values: [0.5, 0.25], dim: 2)
  assert environment.obs_at(obs, 1) == Some(0.25)
  assert environment.obs_at(obs, 2) == None
  assert environment.obs_at(obs, -1) == Some(0.5)
}
