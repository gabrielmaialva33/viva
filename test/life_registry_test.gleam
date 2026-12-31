import gleam/dict
import gleam/erlang/process
import gleam/option.{None, Some}
import viva/infra/supervisor
import viva/memory/memory
import viva/soul/soul
import viva/types
import viva_glyph/glyph

pub fn config_from_seed_preserves_defaults_test() {
  assert types.config_from_seed("first", 1, 0.5, 0.0, [], [])
    == types.default_config("first")
}

pub fn config_from_seed_applies_inherited_values_test() {
  let inherited_glyphs = [glyph.new([9, 9, 9, 9])]
  let relevant_archetypes = [7]
  let config =
    types.config_from_seed(
      "next",
      3,
      0.75,
      2.0,
      inherited_glyphs,
      relevant_archetypes,
    )
  assert config
    == types.VivaConfig(
      ..types.default_config("next"),
      life_number: 3,
      initial_mood: 0.75,
      initial_karma: 2.0,
      inherited_glyphs: inherited_glyphs,
      relevant_archetypes: relevant_archetypes,
    )
}

/// Configured initial conditions must reach both first and subsequent lives.
pub fn initial_mood_and_karma_reach_actor_test() {
  let config = types.config_from_seed("test", 1, 0.75, 2.0, [], [])
  let assert Ok(member) = soul.start_with_config(1, config)
  let first = soul.get_state(member)
  soul.rebirth(
    member,
    types.VivaConfig(..config, life_number: 2, initial_mood: 0.25),
  )
  let second = soul.get_state(member)
  process.send(member, soul.Stop)
  assert first.emotional.pad.pleasure == 0.5
  assert second.emotional.pad.pleasure == -0.5
  assert first.emotional.config == second.emotional.config
  assert first.karma_bank.total_karma == 2.0
    && second.karma_bank.total_karma == 2.0
}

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

fn at_clear_light(karma: Float) {
  let state = soul.init(1, types.default_config("test"))
  let bank =
    memory.KarmaBank(
      ..state.karma_bank,
      clear_light_proximity: 1.0,
      total_karma: karma,
    )
  let assert Ok(member) =
    soul.start_from_state(soul.SoulState(..state, karma_bank: bank))
  let assert Ok(sup) =
    supervisor.start_with_souls(dict.from_list([#(1, member)]))
  #(sup, member)
}

/// A final departure releases the actor as well as its registry entry.
pub fn full_liberation_stops_actor_test() {
  let #(sup, member) = at_clear_light(0.0)
  let assert Ok(pid) = process.subject_owner(member)
  let down =
    process.new_selector()
    |> process.select_specific_monitor(process.monitor(pid), fn(msg) { msg })
  supervisor.kill_viva(sup, 1)
  let state = supervisor.get_state(sup)
  let stopped = process.selector_receive(down, 1000)
  process.send(sup, supervisor.Stop)
  assert dict.size(state.souls) == 0
  let assert Ok(process.ProcessDown(reason: process.Normal, ..)) = stopped
}

/// Partial liberation returns to the same identity to fulfill the vow.
pub fn bodhisattva_returns_test() {
  let #(sup, member) = at_clear_light(1.0)
  supervisor.kill_viva(sup, 1)
  let state = supervisor.get_state(sup)
  assert dict.get(state.souls, 1) == Ok(member)
  let snapshot = soul.get_snapshot(member)
  process.send(sup, supervisor.Stop)
  assert snapshot.alive && snapshot.life_number == 2
  let assert [types.Reborn(1, 2), types.BardoComplete(1, False), ..] =
    state.events
}
