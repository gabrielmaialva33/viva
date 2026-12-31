//// Complete souls executed sequentially in the calling process.

import gleam/dict.{type Dict}
import gleam/list
import viva/soul/soul
import viva/types.{type VivaId}

pub type SequentialSouls =
  Dict(VivaId, soul.SoulState)

pub fn from_souls(souls: List(soul.SoulState)) -> SequentialSouls {
  dict.from_list(list.map(souls, fn(state) { #(state.id, state) }))
}

pub fn apply_input(
  pool: SequentialSouls,
  id: VivaId,
  input: soul.Input,
) -> SequentialSouls {
  case dict.get(pool, id) {
    Ok(state) -> dict.insert(pool, id, soul.advance(state, input))
    Error(_) -> pool
  }
}

pub fn tick(pool: SequentialSouls, dt: Float) -> SequentialSouls {
  dict.map_values(pool, fn(_, state) { soul.advance(state, soul.Step(dt)) })
}
