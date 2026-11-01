import gleam/float
import gleam/list
import viva/soul/soul
import viva/types
import viva_emotion
import viva_emotion/dynamics
import viva_emotion/pad
import viva_emotion/stimulus
import viva_math/random

// Captured from the unmodified actor, before adding the opt-in noise path.
// Catches any change to the default dynamics, body influence or update order.
pub fn zero_noise_preserves_original_trajectory_test() {
  let assert Ok(s) = soul.start(1)
  let expected = [
    pad.Pad(0.18026933333333334, -0.01974299999999999, 0.020732000000000004),
    pad.Pad(0.35861714691276003, -0.03932563391975497, 0.04132383284062),
    pad.Pad(0.5350883819995446, -0.058759076389669346, 0.061764834206733364),
    pad.Pad(0.7097356015260039, -0.07804868672488294, 0.08205992920291524),
  ]
  list.each(expected, fn(want) {
    soul.feel(s, stimulus.Acceptance, 0.2)
    soul.tick(s, 0.1)
    assert soul.get_pad(s) == want
  })
  process.send(s, soul.Stop)
}

import gleam/erlang/process

pub fn noise_replays_seed_and_changes_with_another_seed_test() {
  let a = trajectory(42, 0.05)
  assert a == trajectory(42, 0.05)
  assert a != trajectory(43, 0.05)
  assert a != trajectory(42, 0.0)
}

pub fn actor_noise_uses_viva_config_test() {
  let base = types.default_config("noise-test")
  let config = types.VivaConfig(..base, noise_sigma: 0.05, seed: 42)
  let a = actor_trajectory(config)
  assert a == actor_trajectory(config)
  assert a != actor_trajectory(types.VivaConfig(..config, seed: 43))
  assert a != actor_trajectory(base)
}

fn actor_trajectory(config: types.VivaConfig) -> List(pad.Pad) {
  let assert Ok(actor) = soul.start_with_config(1, config)
  let pads =
    list.map(list.repeat(Nil, 20), fn(_) {
      soul.tick(actor, 0.1)
      soul.get_pad(actor)
    })
  process.send(actor, soul.Stop)
  pads
}

pub fn zero_noise_does_not_consume_seed_test() {
  let seed = random.from_int(42)
  let state = viva_emotion.new()
  let #(got, next) = soul.evolve_emotional(state, 0.0, seed, 0.1)
  let #(want, _) = viva_emotion.tick(state, 0.1)
  assert got == want
  assert random.standard_normal(next) == random.standard_normal(seed)
}

fn trajectory(seed: Int, sigma: Float) -> List(pad.Pad) {
  let #(_, _, pads) =
    list.fold(
      list.repeat(Nil, 100),
      #(viva_emotion.new(), random.from_int(seed), []),
      fn(acc, _) {
        let #(state, rng, pads) = acc
        let #(next, rng) = soul.evolve_emotional(state, sigma, rng, 0.1)
        #(next, rng, [next.pad, ..pads])
      },
    )
  pads
}

pub fn noise_stationary_variance_matches_ou_test() {
  // Isolate the emotional transition from body forcing and resonance.
  // theta=0.1 comes from viva_emotion/dynamics.default_config().decay_rate.
  // Disable cross-axis coupling: sigma²/(2 theta) assumes uncoupled OU axes.
  // Arousal-dependent theta remains; sigma=0.02 keeps its effect small and
  // makes clipping at +/-1 negligible. dt=0.1 gives small Euler bias.
  // 10k burn-in + 100k samples; 25% tolerance allows correlated samples and
  // the small arousal modifier. This tests the production noise transition.
  let config = dynamics.default_config()
  let state =
    viva_emotion.EmotionalState(
      ..viva_emotion.new(),
      pad: pad.neutral(),
      config: dynamics.DynamicsConfig(
        ..config,
        baseline: pad.neutral(),
        coupling_pd: 0.0,
        coupling_da: 0.0,
      ),
    )
  let #(state, rng) =
    list.fold(
      list.repeat(Nil, 10_000),
      #(state, random.from_int(314_159)),
      fn(acc, _) { soul.evolve_emotional(acc.0, 0.02, acc.1, 0.1) },
    )
  let #(_, _, sums, squares) =
    list.fold(
      list.repeat(Nil, 100_000),
      #(state, rng, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
      fn(acc, _) {
        let #(state, rng, sums, squares) = acc
        let #(next, rng) = soul.evolve_emotional(state, 0.02, rng, 0.1)
        let values = [next.pad.pleasure, next.pad.arousal, next.pad.dominance]
        let sums =
          list.map(list.zip(sums, values), fn(pair) { pair.0 +. pair.1 })
        let squares =
          list.map(list.zip(squares, values), fn(pair) {
            pair.0 +. pair.1 *. pair.1
          })
        #(next, rng, sums, squares)
      },
    )
  let expected = 0.02 *. 0.02 /. { 2.0 *. config.decay_rate }
  list.each(list.zip(sums, squares), fn(pair) {
    let mean = pair.0 /. 100_000.0
    let variance = { pair.1 -. 100_000.0 *. mean *. mean } /. 99_999.0
    assert float.absolute_value(variance -. expected) <. expected *. 0.25
  })
}
