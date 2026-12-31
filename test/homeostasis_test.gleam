import gleam/float
import gleam/list
import viva/embodied/embodiment
import viva/soul/soul
import viva/types
import viva_emotion/pad

// Accelerate metabolism so this covers stress onset and exhaustion in 80 s.
fn simulate(steps_per_second: Int, dt: Float, care: Bool) -> soul.SoulState {
  let config = embodiment.BodyConfig(0.01, 0.005, 0.002, 0.1, 0.05)
  let initial = soul.init(1, types.default_config("test"))
  let body = embodiment.new_with_config(config)
  // The body looks after itself, so neglect means having nothing to eat.
  let body = case care {
    True -> body
    False -> embodiment.Body(..body, satiety: 0.0, food_supply: 0.0)
  }
  let start = soul.SoulState(..initial, body: body)
  list.fold(list.repeat(Nil, 80), start, fn(state, _) {
    let next =
      list.fold(list.repeat(Nil, steps_per_second), state, fn(s, _) {
        let next = soul.advance(s, soul.Step(dt))
        assert next.emotional.config == initial.emotional.config
        assert float.absolute_value(next.emotional.pad.pleasure) <. 0.95
        assert float.absolute_value(next.emotional.pad.arousal) <. 0.95
        next
      })
    case care {
      False -> next
      True -> {
        let body =
          next.body
          |> embodiment.apply_stimulus(embodiment.Energize(0.01))
          |> embodiment.apply_stimulus(embodiment.Feed(0.005))
          |> embodiment.apply_stimulus(embodiment.Rest(0.002))
        soul.SoulState(..next, body: body)
      }
    }
  })
}

/// Care keeps pleasure positive without clipping; neglect lowers it.
pub fn homeostasis_refines_in_seconds_test() {
  let cared = simulate(10, 0.1, True)
  let neglected = simulate(10, 0.1, False)
  assert cared.emotional.pad.pleasure >. 0.2
  assert neglected.emotional.pad.pleasure <. 0.0
  assert embodiment.is_suffering(neglected.body)
  assert !embodiment.is_suffering(cared.body)
  list.each([#(cared, True), #(neglected, False)], fn(pair) {
    let fine = simulate(100, 0.01, pair.1)
    assert pad.distance(pair.0.emotional.pad, fine.emotional.pad) <. 0.003
    assert float.absolute_value(pair.0.body.satiety -. fine.body.satiety)
      <. 1.0e-9
  })
}

/// No elapsed time must not spend energy or perturb a noisy trajectory.
pub fn nonpositive_step_is_inert_test() {
  let config =
    types.VivaConfig(..types.default_config("test"), noise_sigma: 0.05)
  let initial = soul.init(1, config)
  assert soul.advance(initial, soul.Step(0.0)) == initial
  assert soul.advance(initial, soul.Step(-0.1)) == initial
}
