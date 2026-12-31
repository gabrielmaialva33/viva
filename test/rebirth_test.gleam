import gleam/dict
import gleam/erlang/process
import gleam/float
import gleam/list
import gleam/option.{None, Some}
import viva/infra/supervisor
import viva/memory/memory
import viva/memory/safety
import viva/soul/soul
import viva/types
import viva_emotion/stimulus
import viva_glyph/glyph

fn place() -> glyph.Glyph {
  glyph.new([9, 9, 9, 9])
}

fn born(legacy: Int) -> soul.SoulState {
  soul.init(1, types.VivaConfig(..types.default_config("first"), legacy:))
  |> soul.advance(soul.Enter(place()))
}

fn repeat(value: a, times: Int, with: fn(a) -> a) -> a {
  case times > 0 {
    True -> repeat(with(value), times - 1, with)
    False -> value
  }
}

fn feel(state: soul.SoulState, what: stimulus.Stimulus, intensity: Float) {
  soul.advance(state, soul.Stimulate(what, intensity))
}

fn live(state: soul.SoulState, seconds: Int) -> soul.SoulState {
  repeat(state, seconds, soul.advance(_, soul.Step(1.0)))
}

fn reborn(state: soul.SoulState) -> soul.SoulState {
  let next =
    types.config_from_seed("next", state.life_number + 1, 0.5, 0.0, [], [])
  soul.init(state.id, soul.heir(state, next))
}

pub fn the_supervisor_passes_memories_on_test() {
  let assert Ok(sup) = supervisor.start_without_telemetry()
  let id = supervisor.spawn_viva(sup)
  let assert Ok(member) = dict.get(supervisor.get_state(sup).souls, id)
  soul.set_context(member, place())
  list.each(list.repeat(Nil, 48), fn(_) {
    soul.feel(member, stimulus.NearDeath, 1.0)
  })
  let first = soul.get_state(member)
  supervisor.kill_viva(sup, id)
  let assert Ok(member) = dict.get(supervisor.get_state(sup).souls, id)
  soul.set_context(member, place())
  let next = soul.get_state(member)
  process.send(sup, supervisor.Stop)

  assert first.life_number == 1 && next.life_number == 2
  assert list.length(next.karma_bank.memories) == types.default_legacy
  assert list.all(next.karma_bank.memories, fn(m) { m.painful })
  assert next.recollection != None
}

pub fn no_legacy_starts_from_an_empty_past_test() {
  let next = born(0) |> feel(stimulus.Threat, 1.0) |> reborn
  assert next.karma_bank.memories == []
  assert next.safety == safety.new(glyph.neutral())
}

/// Dying must not reopen old wounds: they weigh as much as just before.
pub fn memories_keep_their_age_test() {
  let old = born(32) |> feel(stimulus.Threat, 1.0) |> live(7200)
  let assert Some(before) = memory.recollect(old.karma_bank, place())
  let assert Some(after) = memory.recollect(reborn(old).karma_bank, place())
  assert before.confidence <. 0.3
  assert float.absolute_value(after.confidence -. before.confidence) <. 1.0e-9
  // Dates from the previous life would lie in the future of this one.
  assert list.all(reborn(old).karma_bank.memories, fn(m) {
    m.created_at == -7200 && memory.dre_score(m, 0) <=. 1.0
  })
}

pub fn only_the_strongest_memories_pass_test() {
  let next =
    born(3)
    |> repeat(3, feel(_, stimulus.Threat, 1.0))
    |> repeat(20, feel(_, stimulus.Companionship, 0.5))
    |> reborn
  assert list.length(next.karma_bank.memories) == 3
  assert list.all(next.karma_bank.memories, fn(m) { m.karma_weight == 1.0 })
}

pub fn what_was_healed_stays_healed_test() {
  let healed = born(32) |> feel(stimulus.Threat, 1.0) |> live(900)
  let next = soul.advance(reborn(healed), soul.Enter(place()))
  assert next.recollection != None
  assert safety.trust(healed.safety) >. 0.99
  assert safety.trust(next.safety) == safety.trust(healed.safety)
}

pub fn the_soul_keeps_its_nature_test() {
  let next =
    soul.SoulState(
      ..born(7),
      healing: False,
      lifespan: 5.0,
      body_influence: 0.5,
    )
    |> reborn
  assert next.legacy == 7
  assert !next.healing
  assert next.lifespan == 5.0
  assert next.body_influence == 0.5
}

pub fn many_lives_stay_bounded_and_distinct_test() {
  let last =
    repeat(born(32), 20, fn(state) {
      state
      |> soul.advance(soul.Enter(place()))
      |> repeat(40, feel(_, stimulus.Threat, 0.8))
      |> live(60)
      |> reborn
    })
  let ids = list.map(last.karma_bank.memories, fn(m) { m.id })
  assert last.life_number == 21
  assert list.length(ids) == 32
  assert list.length(list.unique(ids)) == 32
  assert list.length(last.safety.places) <= safety.capacity
}

/// One soul repeating one memory over many lives is not a shared experience.
pub fn an_inherited_memory_reaches_the_collective_once_test() {
  let assert Ok(sup) = supervisor.start_without_telemetry()
  let id = supervisor.spawn_viva(sup)
  let assert Ok(member) = dict.get(supervisor.get_state(sup).souls, id)
  soul.feel(member, stimulus.Threat, 1.0)
  list.each(list.repeat(Nil, 30), fn(_) { supervisor.kill_viva(sup, id) })
  let state = supervisor.get_state(sup)
  let assert Ok(member) = dict.get(state.souls, id)
  let last = soul.get_state(member)
  process.send(sup, supervisor.Stop)

  assert last.life_number == 31
  assert list.length(last.karma_bank.memories) == 1
  let assert [shared] = state.creator.akashic_glyphs
  assert shared.contributors == [id]
}
