//// What `soul.advance` does to a soul, stage by stage: the trail of one eventful
//// life, how each input moves the PRNG stream, and the boundaries of each stage.

import gleam/float
import gleam/list
import gleam/option.{None, Some}
import viva/embodied/embodiment
import viva/memory/memory
import viva/memory/narrative
import viva/memory/safety
import viva/soul/cognition
import viva/soul/pad_glyph
import viva/soul/soul
import viva/types
import viva_emotion
import viva_emotion/dynamics
import viva_emotion/pad
import viva_emotion/stimulus
import viva_glyph/glyph
import viva_math/random

/// Imprinting draws its vectors from the PRNG of the process, not from
/// `noise_seed`. Pinning it makes whole states comparable.
@external(erlang, "rand", "seed")
fn pin_process_prng(algorithm: random.Algorithm, seed: Int) -> anything

fn pinned(run: fn() -> a) -> a {
  pin_process_prng(random.Exsss, 7)
  run()
}

fn place() -> glyph.Glyph {
  glyph.new([9, 9, 9, 9])
}

fn elsewhere() -> glyph.Glyph {
  glyph.new([200, 100, 50, 25])
}

fn born(sigma: Float) -> soul.SoulState {
  soul.init(
    1,
    types.VivaConfig(
      ..types.default_config("advance"),
      noise_sigma: sigma,
      seed: 42,
    ),
  )
}

/// A soul with a past: hurt and pleased in one place, then back in it.
fn seasoned(sigma: Float) -> soul.SoulState {
  list.fold(
    [
      soul.Enter(place()),
      soul.Step(0.1),
      soul.Stimulate(stimulus.Threat, 0.8),
      soul.Step(5.0),
      soul.Stimulate(stimulus.Success, 0.5),
      soul.Step(0.1),
      soul.Enter(place()),
    ],
    born(sigma),
    soul.advance,
  )
}

/// The stream after `count` normal draws.
fn drawn(seed: random.Seed, count: Int) -> random.Seed {
  list.fold(list.repeat(Nil, count), seed, fn(seed, _) {
    random.standard_normal(seed).1
  })
}

// --- One life ----------------------------------------------------------------

type Seen {
  Seen(
    pad: pad.Pad,
    tokens: List(Int),
    /// Confidence of the evoked past, zero when there is none
    evoked: Float,
    memories: Int,
    links: Int,
    harms: Int,
    ticks: Int,
    /// Normal samples taken from the noise stream since birth
    draws: Int,
  )
}

fn see(state: soul.SoulState, draws: Int) -> Seen {
  let assert [here, ..] = state.safety.places
  Seen(
    pad: state.emotional.pad,
    tokens: state.current_glyph.tokens,
    evoked: case state.recollection {
      Some(r) -> r.confidence
      None -> 0.0
    },
    memories: list.length(state.karma_bank.memories),
    links: state.narrative.link_count,
    harms: here.harms,
    ticks: state.tick_count,
    draws: draws,
  )
}

fn trail() -> List(#(soul.Input, Seen)) {
  [
    #(
      soul.Enter(place()),
      Seen(pad.Pad(0.0, 0.0, 0.0), [127, 127, 127, 127], 0.0, 0, 0, 0, 0, 0),
    ),
    #(
      soul.Step(0.1),
      Seen(
        pad.Pad(
          0.011431861806685996,
          -0.029957089956587756,
          0.001235104529811924,
        ),
        [128, 123, 127, 129],
        0.0,
        0,
        1,
        0,
        1,
        3,
      ),
    ),
    #(
      soul.Stimulate(stimulus.Threat, 0.8),
      Seen(
        pad.Pad(-0.14856813819331405, 0.3700429100434123, -0.1587648954701881),
        [108, 174, 107, 156],
        0.0,
        1,
        2,
        1,
        1,
        3,
      ),
    ),
    #(
      soul.Step(0.1),
      Seen(
        pad.Pad(-0.11543810750740721, 0.33851761435465044, -0.13919071001510427),
        [112, 170, 109, 152],
        0.0,
        1,
        3,
        1,
        2,
        6,
      ),
    ),
    #(
      soul.Stimulate(stimulus.Rejection, 0.3),
      Seen(
        pad.Pad(-0.2054381075074072, 0.39851761435465044, -0.19919071001510427),
        [101, 178, 102, 161],
        0.0,
        1,
        3,
        2,
        2,
        6,
      ),
    ),
    #(
      soul.Step(1.0),
      Seen(
        pad.Pad(-0.10090346770668282, 0.41226037343023586, -0.20261251862138216),
        [114, 180, 101, 157],
        0.0,
        1,
        4,
        2,
        3,
        9,
      ),
    ),
    #(
      soul.Delta(0.2, -0.1, 0.05),
      Seen(
        pad.Pad(0.09909653229331719, 0.3122603734302358, -0.15261251862138214),
        [140, 167, 108, 151],
        0.0,
        1,
        4,
        2,
        3,
        9,
      ),
    ),
    #(
      soul.Stimulate(stimulus.NearDeath, 1.0),
      Seen(
        pad.Pad(-0.30090346770668286, 1.0, -0.5526125186213822),
        [89, 255, 57, 206],
        0.39017120793890037,
        2,
        5,
        3,
        3,
        9,
      ),
    ),
    #(
      soul.Step(0.0),
      Seen(
        pad.Pad(-0.30090346770668286, 1.0, -0.5526125186213822),
        [89, 255, 57, 206],
        0.39017120793890037,
        2,
        5,
        3,
        3,
        9,
      ),
    ),
    #(
      soul.Enter(elsewhere()),
      Seen(
        pad.Pad(-0.30090346770668286, 1.0, -0.5526125186213822),
        [89, 255, 57, 206],
        0.0,
        2,
        5,
        0,
        3,
        9,
      ),
    ),
    #(
      soul.Stimulate(stimulus.Success, 1.0),
      Seen(
        pad.Pad(0.09909653229331716, 1.0, -0.2526125186213822),
        [140, 255, 95, 184],
        0.0,
        3,
        6,
        0,
        3,
        9,
      ),
    ),
    #(
      soul.Step(60.0),
      Seen(
        pad.Pad(-0.21953832977208085, -1.0, -1.0),
        [99, 0, 0, 221],
        0.0,
        3,
        7,
        0,
        4,
        12,
      ),
    ),
    #(
      soul.Enter(place()),
      Seen(
        pad.Pad(-0.21953832977208085, -1.0, -1.0),
        [99, 0, 0, 221],
        0.6172872298950658,
        3,
        7,
        3,
        4,
        12,
      ),
    ),
    #(
      soul.Step(0.1),
      Seen(
        pad.Pad(-0.23826497897205637, -1.0, -0.9750337537952961),
        [97, 0, 3, 221],
        0.6171843572630408,
        3,
        8,
        3,
        5,
        15,
      ),
    ),
    #(
      soul.Delta(-3.0, 3.0, 0.0),
      Seen(
        pad.Pad(-1.0, 1.0, -0.9750337537952961),
        [0, 255, 3, 253],
        0.6171843572630408,
        3,
        8,
        3,
        5,
        15,
      ),
    ),
    #(
      soul.Step(0.1),
      Seen(
        pad.Pad(0.6830952561944966, 0.8, -0.7416743983474068),
        [214, 229, 32, 222],
        0.6170815017750257,
        3,
        9,
        3,
        6,
        18,
      ),
    ),
  ]
}

/// Recorded before `advance` was split into stages. The discrete values are
/// exact; the floats leave room for another libm.
pub fn eventful_life_keeps_its_recorded_trail_test() {
  let start = born(0.05)
  list.fold(trail(), start, fn(state, entry) {
    let #(input, want) = entry
    let next = soul.advance(state, input)
    let got = see(next, want.draws)
    assert Seen(..got, pad: want.pad, evoked: want.evoked) == want
    assert pad.distance(got.pad, want.pad) <. 1.0e-12
    assert float.absolute_value(got.evoked -. want.evoked) <. 1.0e-12
    assert next.noise_seed == drawn(start.noise_seed, want.draws)
    next
  })
}

/// The actor is the same transition behind a mailbox.
pub fn actor_lives_the_recorded_trail_test() {
  let config =
    types.VivaConfig(
      ..types.default_config("advance"),
      noise_sigma: 0.05,
      seed: 42,
    )
  let assert Ok(actor) = soul.start_with_config(1, config)
  let end =
    list.fold(trail(), born(0.05), fn(state, entry) {
      case entry.0 {
        soul.Stimulate(what, intensity) -> soul.feel(actor, what, intensity)
        soul.Step(dt) -> soul.tick(actor, dt)
        soul.Delta(p, a, d) -> soul.apply_delta(actor, p, a, d)
        soul.Enter(context) -> soul.set_context(actor, context)
      }
      let next = soul.advance(state, entry.0)
      // The imprint holds vectors drawn by each process on its own.
      assert soul.SoulState(..soul.get_state(actor), imprint: next.imprint)
        == next
      next
    })
  assert end.tick_count > 0
  soul.kill(actor)
}

// --- Seed progression --------------------------------------------------------

pub fn only_a_noisy_step_draws_and_draws_three_test() {
  let silent = [
    soul.Step(0.0),
    soul.Step(-1.0),
    soul.Delta(0.1, 0.1, 0.1),
    soul.Enter(elsewhere()),
    soul.Stimulate(stimulus.Threat, 1.0),
    soul.Stimulate(stimulus.Success, 0.0),
  ]
  list.each([0.0, 0.05], fn(sigma) {
    let state = seasoned(sigma)
    list.each(silent, fn(input) {
      assert soul.advance(state, input).noise_seed == state.noise_seed
    })
  })

  // The length of the step does not matter, only that time passes.
  let noisy = seasoned(0.05)
  list.each([1.0e-9, 0.1, 5000.0], fn(dt) {
    assert soul.advance(noisy, soul.Step(dt)).noise_seed
      == drawn(noisy.noise_seed, 3)
  })
  list.each([0.0, -0.05], fn(sigma) {
    let quiet = soul.SoulState(..noisy, noise_sigma: sigma)
    assert soul.advance(quiet, soul.Step(0.1)).noise_seed == noisy.noise_seed
  })
}

// --- Step --------------------------------------------------------------------

/// Each stage reads the output of the ones before it and the soul as it was:
/// the setpoint feels the body after it lived and the past before it fades.
/// Exact equality, so the order of the float operations counts too.
pub fn step_composes_its_stages_in_order_test() {
  let calm = seasoned(0.0)
  let noisy = seasoned(0.05)
  // Sad and under a glaring light, so the imprint notes the energy it had.
  let threatened =
    soul.SoulState(
      ..soul.advance(noisy, soul.Delta(-0.5, 0.0, 0.0)),
      body: embodiment.Body(..noisy.body, energy: 0.35, satiety: 0.2),
      last_sensation: soul.SensationInput(900, 900, True, Some("stranger")),
    )
  list.each([calm, noisy, threatened], fn(state) {
    let state = soul.SoulState(..state, healing: False)
    let dt = 0.1
    let assert Some(past) = state.recollection
    let config = state.emotional.config

    let body = embodiment.live(state.body, dt)
    let offset = embodiment.to_pad_delta(body)
    let bodily =
      pad.add(
        config.baseline,
        pad.scale(pad.new(offset.x, offset.y, offset.z), state.body_influence),
      )
    let target =
      pad.lerp(bodily, past.feeling, state.memory_influence *. past.confidence)
    let #(moved, noise_seed) =
      soul.evolve_emotional(
        viva_emotion.EmotionalState(
          ..state.emotional,
          config: dynamics.DynamicsConfig(..config, baseline: target),
        ),
        state.noise_sigma,
        state.noise_seed,
        dt,
      )
    let emotional = viva_emotion.EmotionalState(..moved, config: config)
    let current_glyph = pad_glyph.encode(emotional.pad)
    let thought =
      pinned(fn() {
        cognition.new(
          state.self_model,
          state.narrative,
          state.imprint,
          state.inner_life,
        )
        |> cognition.tick(
          emotional.pad,
          current_glyph,
          state.current_glyph,
          soul.to_sensory_input(state.last_sensation),
          body.energy,
          state.tick_count + 1,
        )
      })

    assert pinned(fn() { soul.advance(state, soul.Step(dt)) })
      == soul.SoulState(
        ..state,
        emotional:,
        current_glyph:,
        body:,
        noise_seed:,
        karma_bank: state.karma_bank
          |> memory.update_clear_light(current_glyph)
          |> memory.advance(dt),
        self_model: thought.self_model,
        narrative: thought.narrative,
        imprint: thought.imprint,
        inner_life: thought.inner_life,
        tick_count: state.tick_count + 1,
        age: state.age +. dt,
        recollection: memory.fade(state.recollection, dt),
        safety: safety.stay(state.safety, dt),
      )
  })
}

/// With both influences off, the setpoint is the personality alone.
pub fn numb_soul_without_memory_follows_its_baseline_test() {
  let state =
    soul.SoulState(..seasoned(0.05), body_influence: 0.0, memory_influence: 0.0)
  let #(want, _) =
    soul.evolve_emotional(state.emotional, 0.05, state.noise_seed, 0.1)
  assert soul.advance(state, soul.Step(0.1)).emotional == want
}

/// Death is decided outside: the transition neither checks nor changes it.
pub fn dead_soul_still_advances_test() {
  let state = soul.death_state(seasoned(0.05))
  let next = soul.advance(state, soul.Step(0.1))
  assert !next.alive
  assert next.tick_count == state.tick_count + 1
}

// --- Stimulate ---------------------------------------------------------------

/// The past is evoked before the new memory is stored, and the narrative and
/// the trajectory start from the glyph before the stimulus.
pub fn memorable_blow_goes_through_every_stage_test() {
  let state = seasoned(0.05)
  let emotional = viva_emotion.feel(state.emotional, stimulus.Threat, 0.8)
  let current_glyph = pad_glyph.encode(emotional.pad)
  let assert [f1, f2, f3, f4] = state.current_glyph.tokens
  let assert [t1, t2, t3, t4] = current_glyph.tokens
  let trajectory =
    glyph.new([128 + t1 - f1, 128 + t2 - f2, 128 + t3 - f3, 128 + t4 - f4])

  assert soul.advance(state, soul.Stimulate(stimulus.Threat, 0.8))
    == soul.SoulState(
      ..state,
      emotional:,
      current_glyph:,
      recollection: memory.recollect(state.karma_bank, place()),
      karma_bank: memory.remember(
        state.karma_bank,
        current_glyph,
        place(),
        Some(trajectory),
        0.8,
        painful: True,
      ),
      narrative: narrative.record_caused(
        state.narrative,
        state.current_glyph,
        current_glyph,
        state.tick_count,
      ),
      safety: safety.hurt(state.safety),
    )
}

pub fn first_memory_does_not_recall_itself_test() {
  let first = soul.advance(born(0.0), soul.Stimulate(stimulus.Threat, 1.0))
  assert first.recollection == None
  assert list.length(first.karma_bank.memories) == 1
  let second = soul.advance(first, soul.Stimulate(stimulus.Threat, 1.0))
  assert second.recollection
    == memory.recollect(first.karma_bank, first.context_glyph)
}

/// 0.3 is still forgettable. What is not remembered leaves the bank, the
/// narrative and the evoked past alone, but a blow is a blow.
pub fn weak_stimulus_only_moves_the_mood_and_the_safety_test() {
  let state = seasoned(0.05)
  let faded =
    soul.SoulState(..state, recollection: memory.fade(state.recollection, 60.0))
  let expect = fn(what, intensity, safety) {
    let emotional = viva_emotion.feel(faded.emotional, what, intensity)
    assert soul.advance(faded, soul.Stimulate(what, intensity))
      == soul.SoulState(
        ..faded,
        emotional:,
        current_glyph: pad_glyph.encode(emotional.pad),
        safety:,
      )
  }
  expect(stimulus.Threat, 0.3, safety.hurt(faded.safety))
  expect(stimulus.Threat, 1.0e-9, safety.hurt(faded.safety))
  expect(stimulus.Threat, 0.0, faded.safety)
  expect(stimulus.Threat, -0.5, faded.safety)
  expect(stimulus.Success, 0.3, faded.safety)

  let remembered =
    soul.advance(faded, soul.Stimulate(stimulus.Threat, 0.3000001))
  assert list.length(remembered.karma_bank.memories)
    == list.length(faded.karma_bank.memories) + 1
  assert remembered.recollection != faded.recollection
}

/// A memorable stimulus that leaves the glyph where it was caused nothing.
pub fn unchanged_glyph_is_remembered_but_not_narrated_test() {
  let state = born(0.0)
  let floor =
    soul.advance(state, soul.Delta(-2.0, 2.0, -2.0))
    |> soul.advance(soul.Stimulate(stimulus.Threat, 1.0))
  assert floor.current_glyph.tokens == [0, 255, 0, 255]
  assert floor.narrative == state.narrative
  assert list.length(floor.karma_bank.memories) == 1
}

// --- Delta and Enter ---------------------------------------------------------

pub fn delta_moves_only_the_mood_and_stays_in_the_cube_test() {
  let state = seasoned(0.05)
  let was = state.emotional.pad
  let expect = fn(delta, shifted) {
    assert soul.advance(state, delta)
      == soul.SoulState(
        ..state,
        emotional: viva_emotion.EmotionalState(..state.emotional, pad: shifted),
        current_glyph: pad_glyph.encode(shifted),
      )
  }
  expect(
    soul.Delta(0.2, -0.1, 0.05),
    pad.Pad(was.pleasure +. 0.2, was.arousal -. 0.1, was.dominance +. 0.05),
  )
  expect(soul.Delta(-3.0, 3.0, 0.0), pad.Pad(-1.0, 1.0, was.dominance))
}

pub fn enter_changes_only_what_depends_on_the_place_test() {
  let state = seasoned(0.05)
  list.each([place(), elsewhere(), glyph.neutral()], fn(context) {
    assert soul.advance(state, soul.Enter(context))
      == soul.SoulState(
        ..state,
        context_glyph: context,
        recollection: memory.recollect(state.karma_bank, context),
        safety: safety.enter(state.safety, context),
      )
  })
}
