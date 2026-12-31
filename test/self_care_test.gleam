import gleam/float
import gleam/list
import viva/embodied/embodiment.{type Body}
import viva/infra/supervisor

const dt = 0.1

fn live_for(body: Body, seconds: Int, check: fn(Body) -> Nil) -> Body {
  list.fold(list.repeat(Nil, seconds * 10), body, fn(body, _) {
    let next = embodiment.live(body, dt)
    check(next)
    next
  })
}

fn ignore(_: Body) -> Nil {
  Nil
}

/// With food around, the body looks after itself for hours.
pub fn body_sustains_itself_test() {
  list.each(
    [
      embodiment.default_config(),
      embodiment.fast_metabolism(),
      embodiment.slow_metabolism(),
    ],
    fn(config) {
      live_for(embodiment.new_with_config(config), 10_800, fn(body) {
        assert !embodiment.is_suffering(body)
        assert !embodiment.is_critical(body)
        assert body.stress <. 0.2
      })
    },
  )
}

/// Self-care is not immortality: without food it suffers and cannot recover.
pub fn famine_leads_to_suffering_test() {
  let famine =
    embodiment.new()
    |> embodiment.apply_stimulus(embodiment.FoodSupply(0.0))
    |> live_for(3600, ignore)
  assert embodiment.is_suffering(famine)
  assert famine.satiety <. 0.01

  // Food coming back in time is enough to recover.
  let fed =
    famine
    |> embodiment.apply_stimulus(embodiment.FoodSupply(1.0))
    |> live_for(900, ignore)
  assert !embodiment.is_suffering(fed)
  assert fed.stress <. 0.1
}

/// Activities last; the body does not flicker between them.
pub fn activities_are_stable_test() {
  let #(_, switches) =
    list.fold(list.repeat(Nil, 36_000), #(embodiment.new(), 0), fn(acc, _) {
      let #(body, switches) = acc
      let next = embodiment.live(body, dt)
      case next.activity == body.activity {
        True -> #(next, switches)
        False -> #(next, switches + 1)
      }
    })
  assert switches >= 4
  assert switches <= 60
}

/// The outcome follows simulated time, not the tick rate.
pub fn self_care_does_not_depend_on_tick_rate_test() {
  let run = fn(steps, dt) {
    list.fold(list.repeat(Nil, steps), embodiment.new(), fn(body, _) {
      embodiment.live(body, dt)
    })
  }
  let coarse = run(20_000, 0.1)
  let fine = run(200_000, 0.01)
  assert float.absolute_value(coarse.energy -. fine.energy) <. 0.02
  assert float.absolute_value(coarse.satiety -. fine.satiety) <. 0.02
  assert float.absolute_value(coarse.rest -. fine.rest) <. 0.02
}

/// A supervised soul lives past the point where neglect used to kill it.
pub fn supervised_soul_survives_on_its_own_test() {
  let assert Ok(sup) = supervisor.start_without_telemetry()
  let id = supervisor.spawn_viva(sup)
  list.each(list.repeat(Nil, 90), fn(_) {
    list.each(list.repeat(Nil, 100), fn(_) { supervisor.global_tick(sup, dt) })
    assert supervisor.list_alive(sup) == [id]
  })
  let state = supervisor.get_state(sup)
  assert state.tick == 9000
  assert list.length(state.events) == 1
}
