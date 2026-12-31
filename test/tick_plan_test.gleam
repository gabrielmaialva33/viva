//// Boundaries of the decisions taken in one supervisor tick.

import gleam/dict
import gleam/list
import gleam/option.{type Option, None, Some}
import viva/infra/tick_plan
import viva/soul/soul
import viva/types
import viva_emotion/pad
import viva_glyph/glyph

fn seen(id: Int, pleasure: Float) -> soul.Observation {
  soul.Observation(
    snapshot: types.VivaSnapshot(
      id:,
      pad: pad.Pad(pleasure, 0.0, 0.0),
      glyph: glyph.neutral(),
      alive: True,
      tick: 1,
      life_number: 1,
      age: 0.1,
    ),
    suffering: False,
    expired: False,
    checkpoint: None,
  )
}

fn saved(id: Int, checkpoint: Option(soul.SoulState)) {
  soul.Observation(..seen(id, 0.0), checkpoint:)
}

/// The handles are strings here: the plan must pass them along untouched.
fn decide(observed, misses) {
  tick_plan.decide(
    [#(3, "three"), #(1, "one"), #(2, "two")],
    dict.from_list(
      list.map(observed, fn(o: soul.Observation) { #(o.snapshot.id, o) }),
    ),
    dict.from_list(misses),
  )
}

pub fn deadlines_share_the_start_of_the_tick_test() {
  assert tick_plan.snapshot_deadline(1000) == 1200
  assert tick_plan.tick_deadline(1000) == 1750
  // Erlang's monotonic clock usually starts below zero.
  assert tick_plan.snapshot_deadline(-1000) == -800
  assert tick_plan.tick_deadline(-1000) == -250
}

pub fn checkpoint_is_due_every_sixteenth_tick_test() {
  let ticks = [1, 15, 16, 17, 31, 32, 33]
  assert list.filter(ticks, tick_plan.checkpoint_due) == [16, 32]
}

pub fn despair_starts_below_the_threshold_test() {
  let plan = decide([seen(1, -0.7), seen(2, -0.7000001), seen(3, 1.0)], [])
  assert plan.dying == [2]
}

pub fn age_and_suffering_kill_a_happy_soul_test() {
  let old = soul.Observation(..seen(1, 1.0), expired: True)
  let starving = soul.Observation(..seen(3, 1.0), suffering: True)
  assert decide([old, starving, seen(2, 1.0)], []).dying == [3, 1]
}

/// Registry order, whatever the order of the answers.
pub fn deaths_and_replacements_follow_the_registry_test() {
  assert decide([seen(1, -1.0), seen(2, -1.0), seen(3, -1.0)], []).dying
    == [3, 1, 2]
  assert decide([], [#(1, 2), #(2, 2), #(3, 2)]).silent
    == [#(3, "three"), #(1, "one"), #(2, "two")]
}

pub fn third_miss_in_a_row_replaces_the_soul_test() {
  let plan = decide([], [#(1, 1), #(2, 2)])
  assert plan.misses == dict.from_list([#(1, 2), #(2, 3), #(3, 1)])
  assert plan.silent == [#(2, "two")]
  assert plan.dying == []
  // Still due if an earlier replacement did not happen.
  assert decide([seen(1, 0.0), seen(3, 0.0)], [#(2, 7)]).silent == [#(2, "two")]
}

/// One answer clears the strikes, and a soul that left is forgotten.
pub fn answer_clears_the_misses_test() {
  let plan =
    decide([seen(1, 0.0), seen(2, -1.0), seen(3, 0.0)], [
      #(1, 2),
      #(2, 2),
      #(9, 2),
    ])
  assert plan.misses == dict.new()
  assert plan.silent == []
  assert plan.dying == [2]
}

pub fn only_sent_states_are_checkpointed_test() {
  let state = soul.init(1, types.default_config("saved"))
  let plan = decide([saved(1, Some(state)), saved(2, None)], [])
  assert plan.checkpoints == dict.from_list([#(1, state)])
}

pub fn no_souls_need_nothing_test() {
  let plan = tick_plan.decide([], dict.new(), dict.from_list([#(1, 2)]))
  assert plan == tick_plan.Plan(dict.new(), [], dict.new(), [])
}
