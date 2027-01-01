import gleam/float
import gleam/int
import gleam/list
import gleam/option.{None}
import viva/memory/memory
import viva/memory/safety
import viva/soul/pad_glyph
import viva/soul/soul
import viva/types
import viva_emotion
import viva_emotion/pad
import viva_emotion/stimulus
import viva_glyph/glyph

const dt = 0.1

fn place() -> glyph.Glyph {
  glyph.new([9, 9, 9, 9])
}

fn elsewhere() -> glyph.Glyph {
  glyph.new([200, 100, 50, 25])
}

fn born(healing: Bool) -> soul.SoulState {
  soul.init(1, types.VivaConfig(..types.default_config("safety"), healing:))
  |> soul.advance(soul.Enter(place()))
}

fn repeat(value: a, times: Int, with: fn(a) -> a) -> a {
  case times > 0 {
    True -> repeat(with(value), times - 1, with)
    False -> value
  }
}

fn live(state: soul.SoulState, seconds: Int, dt: Float) -> soul.SoulState {
  let ticks = float.round(int.to_float(seconds) /. dt)
  repeat(state, ticks, soul.advance(_, soul.Step(dt)))
}

fn blow(state: soul.SoulState) -> soul.SoulState {
  soul.advance(state, soul.Stimulate(stimulus.Threat, 0.8))
}

fn wounded(healing: Bool) -> soul.SoulState {
  born(healing) |> blow |> live(5, dt) |> blow |> live(5, dt) |> blow
}

fn pleasure(state: soul.SoulState) -> Float {
  state.emotional.pad.pleasure
}

fn return_to(state: soul.SoulState, context: glyph.Glyph) -> Float {
  state
  |> soul.advance(soul.Enter(context))
  |> live(20, dt)
  |> pleasure
}

pub fn calm_in_the_place_heals_it_and_keeps_the_memory_test() {
  let state = wounded(True)
  assert safety.trust(state.safety) <. 0.01

  let healed = live(state, 600, dt)
  assert safety.trust(healed.safety) >. 0.99
  assert list.map(healed.karma_bank.memories, fn(m) { m.karma_weight })
    == list.map(state.karma_bank.memories, fn(m) { m.karma_weight })
}

pub fn healing_lifts_the_mood_on_return_test() {
  let come_back = fn(healing) {
    wounded(healing)
    |> live(600, dt)
    |> soul.advance(soul.Enter(elsewhere()))
    |> live(60, dt)
    |> return_to(place())
  }
  assert come_back(True) >. come_back(False) +. 0.02
}

pub fn a_new_blow_brings_the_fear_back_at_once_test() {
  let healed = live(wounded(True), 600, dt)
  assert safety.trust(healed.safety) >. 0.99
  assert safety.trust(blow(healed).safety) <. 0.01
}

pub fn time_elsewhere_teaches_nothing_about_the_place_test() {
  let away =
    wounded(True)
    |> soul.advance(soul.Enter(elsewhere()))
    |> live(600, dt)
    |> soul.advance(soul.Enter(place()))
  assert safety.trust(away.safety) <. 0.01
}

pub fn healing_one_place_leaves_the_others_feared_test() {
  let state =
    born(True)
    |> soul.advance(soul.Enter(elsewhere()))
    |> blow
    |> soul.advance(soul.Enter(place()))
    |> blow
    |> live(600, dt)
  assert safety.trust(state.safety) >. 0.9
  let back = soul.advance(state, soul.Enter(elsewhere()))
  assert safety.trust(back.safety) <. 0.01
}

/// A fear whose place was never learned about still heals, as from one blow.
pub fn inherited_fear_can_heal_test() {
  let past =
    memory.new(1)
    |> memory.remember(
      pad_glyph.encode(pad.new(-0.9, 0.6, -0.6)),
      place(),
      None,
      1.0,
      painful: True,
    )
  let inherited = memory.from_transcendent(2, past.memories, 0.5)
  let state = soul.SoulState(..born(True), karma_bank: inherited)
  let state = soul.advance(state, soul.Enter(place()))
  assert safety.trust(state.safety) <. 0.01
  assert safety.trust(live(state, 900, dt).safety) >. 0.99
}

pub fn a_blow_counts_when_pleasure_is_already_at_the_floor_test() {
  let state = born(True)
  let floor =
    soul.SoulState(
      ..state,
      emotional: viva_emotion.EmotionalState(
        ..state.emotional,
        pad: pad.new(-1.0, 0.0, 0.0),
      ),
    )
  let assert [here, ..] = blow(floor).safety.places
  assert here.harms == 1
}

pub fn good_moments_are_not_blows_test() {
  let state =
    born(True) |> soul.advance(soul.Stimulate(stimulus.Companionship, 0.8))
  let assert [here, ..] = state.safety.places
  assert here.harms == 0
}

pub fn trust_does_not_depend_on_the_step_size_test() {
  let trust = fn(dt) { safety.trust(live(wounded(True), 200, dt).safety) }
  assert float.absolute_value(trust(0.1) -. trust(0.05)) <. 1.0e-6
  assert float.absolute_value(trust(0.1) -. trust(0.2)) <. 1.0e-6
}

/// Kept in a place that never stops hurting, she must not learn to trust it,
/// however rare the blows: this is where a fixed calm time fails.
pub fn danger_is_never_trusted_for_long_test() {
  use interval <- list.each([5, 20, 80])
  let seconds = 400 * interval
  let chance = 1.0 /. int.to_float(interval)
  let start = #(safety.new(place()), 0.0, 12_345)
  let #(_, total, _) =
    repeat(start, seconds, fn(acc) {
      let #(place, total, seed) = acc
      let seed = { seed * 1_103_515_245 + 12_345 } % 2_147_483_648
      let draw = int.to_float(seed) /. 2_147_483_648.0
      let place = case draw <. chance {
        True -> safety.hurt(place)
        False -> place
      }
      #(safety.stay(place, 1.0), total +. safety.trust(place), seed)
    })
  assert total /. int.to_float(seconds) <. 0.03
}

pub fn places_are_bounded_test() {
  let many =
    list.repeat(Nil, 300)
    |> list.index_fold(safety.new(place()), fn(acc, _, i) {
      safety.enter(acc, glyph.new([i, i * 7, i * 13, i * 29]))
    })
  assert list.length(many.places) <= safety.capacity
}

pub fn a_forgotten_blow_leaves_other_memories_alone_test() {
  let happy = soul.advance(_, soul.Stimulate(stimulus.Success, 1.0))
  let hurt =
    repeat(born(True), memory.capacity, happy)
    |> soul.advance(soul.Enter(elsewhere()))
    |> soul.advance(soul.Stimulate(stimulus.Threat, 0.4))
  assert list.length(hurt.karma_bank.memories) == memory.capacity
  assert !list.any(hurt.karma_bank.memories, fn(m) { m.painful })
}

pub fn blows_too_weak_to_remember_still_break_the_calm_test() {
  let healed = live(wounded(True), 600, dt)
  let nagged = soul.advance(healed, soul.Stimulate(stimulus.NearDeath, 0.3))
  assert safety.trust(healed.safety) >. 0.99
  assert safety.trust(nagged.safety) <. 0.01
}

/// A blow taken in high spirits leaves a pleasant memory.
pub fn healing_never_lowers_the_mood_test() {
  let happy = soul.advance(_, soul.Stimulate(stimulus.Success, 1.0))
  let come_back = fn(healing) {
    born(healing)
    |> soul.advance(soul.Enter(elsewhere()))
    |> repeat(2, happy)
    |> soul.advance(soul.Enter(place()))
    |> soul.advance(soul.Stimulate(stimulus.Threat, 1.0))
    |> live(900, dt)
    |> return_to(place())
  }
  assert come_back(True) >=. come_back(False)
}

pub fn absurd_time_steps_stay_finite_test() {
  let state =
    repeat(born(True), 120, blow)
    |> soul.advance(soul.Step(1.0e308))
    |> soul.advance(soul.Enter(place()))
    |> soul.advance(soul.Step(dt))
  assert safety.trust(state.safety) >. 0.99
}

/// A step that a clock could not count is refused whole: no tick, no noise, no
/// change in the body. The largest one that fits is still lived.
pub fn a_step_beyond_the_clock_changes_nothing_test() {
  let state =
    soul.init(
      1,
      types.VivaConfig(..types.default_config("safety"), noise_sigma: 0.05),
    )
  let largest = 1.7976931348623157e308
  let old = soul.advance(state, soul.Step(1.0e308))
  assert old.age == 1.0e308 && old.tick_count == 1
  assert soul.advance(old, soul.Step(1.0e308)) == old
  assert soul.advance(old, soul.Step(largest)) == old
  let oldest = soul.advance(state, soul.Step(largest))
  assert oldest.age == largest
  assert soul.advance(oldest, soul.Step(largest)) == oldest
  // The bank keeps a clock of its own.
  let bank = memory.KarmaBank(..state.karma_bank, clock: largest)
  let late = soul.SoulState(..state, karma_bank: bank)
  assert soul.advance(late, soul.Step(1.0e308)) == late
}

/// What happens today, far beyond any life: exposure stops at its cap, so a
/// blow taken there never heals.
pub fn harm_at_exposure_cap_test() {
  let here = safety.new(place()) |> safety.hurt
  let cap = 1.0e12
  // Long before the cap, the same blow heals.
  let late = here |> safety.stay(1.0e6) |> safety.hurt
  assert safety.trust(late) <. 0.001
  assert safety.trust(safety.stay(late, 1.0e7)) >. 0.99

  let capped = here |> safety.stay(cap) |> safety.hurt
  let after = safety.stay(capped, cap)
  assert after == capped
  assert safety.trust(after) == 1.0 /. 1001.0
}
