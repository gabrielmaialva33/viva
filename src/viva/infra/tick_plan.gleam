//// What the supervisor decides in one tick. Pure: no clock, process or message.
////
//// The coordinator does the effects around these decisions, in this order:
//// tick and query the souls, save the misses and checkpoints, finish the
//// deaths, replace the silent souls and only then publish telemetry.

import gleam/dict.{type Dict}
import gleam/list
import gleam/option.{None, Some}
import gleam/result
import viva/soul/soul
import viva/types.{type VivaId}

/// Pleasure threshold below which soul falls into despair
/// PAD range is -1.0 to 1.0
const despair_threshold: Float = -0.7

const checkpoint_interval = 16

const max_misses = 3

const tick_budget_ms = 750

const snapshot_budget_ms = 200

/// Decisions of one tick, given the answers that arrived in time.
/// `member` is the coordinator's handle to a soul and is only passed along.
@internal
pub type Plan(member) {
  Plan(
    /// States to save in the vault
    checkpoints: Dict(VivaId, soul.SoulState),
    /// Souls that enter bardo, in registry order
    dying: List(VivaId),
    /// Consecutive ticks without an answer. One answer clears the count.
    misses: Dict(VivaId, Int),
    /// Souls silent for too long, to be replaced, in registry order
    silent: List(#(VivaId, member)),
  )
}

/// Limit for the first query of a tick, and for a death outside a tick.
@internal
pub fn snapshot_deadline(started: Int) -> Int {
  started + snapshot_budget_ms
}

/// Limit shared by every other query of the same tick.
@internal
pub fn tick_deadline(started: Int) -> Int {
  started + tick_budget_ms
}

/// Whether the souls must send their whole state in this tick.
@internal
pub fn checkpoint_due(tick: Int) -> Bool {
  tick % checkpoint_interval == 0
}

/// A soul without an observation missed the tick: it is counted, not judged.
@internal
pub fn decide(
  members: List(#(VivaId, member)),
  observed: Dict(VivaId, soul.Observation),
  previous_misses: Dict(VivaId, Int),
) -> Plan(member) {
  let misses = count_misses(members, observed, previous_misses)
  Plan(
    checkpoints: checkpoints(observed),
    dying: list.filter_map(members, fn(pair) {
      use observation <- result.try(dict.get(observed, pair.0))
      case is_dying(observation) {
        True -> Ok(pair.0)
        False -> Error(Nil)
      }
    }),
    misses: misses,
    silent: list.filter(members, fn(pair) {
      result.unwrap(dict.get(misses, pair.0), 0) >= max_misses
    }),
  )
}

fn is_dying(observation: soul.Observation) -> Bool {
  observation.expired
  || observation.snapshot.pad.pleasure <. despair_threshold
  || observation.suffering
}

fn count_misses(
  members: List(#(VivaId, member)),
  observed: Dict(VivaId, soul.Observation),
  previous: Dict(VivaId, Int),
) -> Dict(VivaId, Int) {
  list.fold(members, dict.new(), fn(acc, pair) {
    let id = pair.0
    case dict.has_key(observed, id) {
      True -> acc
      False ->
        dict.insert(acc, id, result.unwrap(dict.get(previous, id), 0) + 1)
    }
  })
}

fn checkpoints(
  observed: Dict(VivaId, soul.Observation),
) -> Dict(VivaId, soul.SoulState) {
  dict.fold(observed, dict.new(), fn(acc, id, observation) {
    case observation.checkpoint {
      Some(saved) -> dict.insert(acc, id, saved)
      None -> acc
    }
  })
}
