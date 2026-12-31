import gleam/dict
import gleam/erlang/process
import gleam/option.{None, Some}
import viva/infra/supervisor
import viva/soul/soul
import viva/types

/// Reincarnation advances the life counter, not the identity allocator.
pub fn repeated_rebirth_keeps_identity_test() {
  let assert Ok(sup) = supervisor.start_without_telemetry()
  let id = supervisor.spawn_viva(sup)
  supervisor.kill_viva(sup, id)
  supervisor.kill_viva(sup, id)
  let state = supervisor.get_state(sup)
  let assert Ok(member) = dict.get(state.souls, id)
  let snapshot = soul.get_snapshot(member)
  let fresh = supervisor.spawn_viva(sup)
  process.send(sup, supervisor.Stop)
  assert snapshot.life_number == 3
  assert fresh == id + 1
  let assert [current, previous, first] = state.creator.life_registry
  assert current.viva_id == id && previous.viva_id == id && first.viva_id == id
  assert current.life_number == 3 && current.death_tick == None
  assert previous.life_number == 2 && previous.death_tick == Some(0)
  assert first.life_number == 1 && first.death_tick == Some(0)
  let assert [types.Reborn(_, 3), ..] = state.events
}

/// A resumed soul may have a sparse id and already be in a later life.
pub fn imported_registry_tracks_current_life_test() {
  let config = types.VivaConfig(..types.default_config("test"), life_number: 4)
  let assert Ok(member) = soul.start_with_config(9, config)
  let assert Ok(sup) =
    supervisor.start_with_souls(dict.from_list([#(9, member)]))
  supervisor.kill_viva(sup, 9)
  let fresh = supervisor.spawn_viva(sup)
  let state = supervisor.get_state(sup)
  process.send(sup, supervisor.Stop)
  let assert [new, reborn, imported] = state.creator.life_registry
  assert fresh == 10 && new.viva_id == fresh
  assert reborn.viva_id == 9 && reborn.life_number == 5
  assert imported.life_number == 4 && imported.death_tick == Some(0)
}

/// Import must not route events for one id to another actor.
pub fn mismatched_import_is_rejected_test() {
  let assert Ok(member) = soul.start(1)
  let result = supervisor.start_with_souls(dict.from_list([#(2, member)]))
  process.send(member, soul.Stop)
  let assert Error(_) = result
}
