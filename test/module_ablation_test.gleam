import gleam/list
import viva/embodied/embodiment
import viva/experiments/module_ablation.{Effect, Modules, Run}
import viva/soul/soul
import viva/types

fn synthetic(outcome: fn(module_ablation.Modules) -> Float) {
  use seed <- list.flat_map([1, 2, 3])
  use modules <- list.map(module_ablation.conditions())
  Run(seed, modules, [#("score", outcome(modules))])
}

fn effect(runs: List(module_ablation.Run), factors: String) -> Float {
  let assert Ok(found) =
    list.find(module_ablation.effects(runs), fn(e) { e.factors == factors })
  found.mean
}

pub fn conditions_cover_the_whole_factorial_once_test() {
  let labels = list.map(module_ablation.conditions(), module_ablation.label)
  assert list.length(list.unique(labels)) == 16
  assert list.first(labels) == Ok("-")
  assert list.last(labels) == Ok("MBRC")
}

pub fn independent_modules_show_no_interaction_test() {
  let runs =
    synthetic(fn(m) {
      case m.memory {
        True -> 2.0
        False -> 0.0
      }
    })
  assert effect(runs, "M") == 2.0
  assert effect(runs, "B") == 0.0
  assert effect(runs, "MB") == 0.0
}

pub fn an_outcome_that_needs_both_modules_is_an_interaction_test() {
  let runs =
    synthetic(fn(m) {
      case m.memory && m.body {
        True -> 4.0
        False -> 0.0
      }
    })
  assert effect(runs, "MB") == 2.0
  assert effect(runs, "MC") == 0.0
}

pub fn the_control_stays_out_of_the_factorial_test() {
  let runs = synthetic(fn(_) { 1.0 })
  let control = Run(1, module_ablation.control, [#("score", 100.0)])
  assert effect([control, ..runs], "M") == 0.0
  let assert [Effect(factors: "place", mean: mean, ..)] =
    module_ablation.place_knowledge([control, ..runs])
  assert mean == -99.0
  assert module_ablation.label(module_ablation.control) == "MBRC*"
  assert Modules(..module_ablation.control, place_blind: False)
    |> module_ablation.label
    == "MBRC"
}

pub fn a_numb_soul_does_not_feel_its_body_test() {
  let live = fn(influence, food) {
    let config =
      types.VivaConfig(
        ..types.default_config("numb"),
        body_influence: influence,
      )
    let state = soul.init(1, config)
    let hungry =
      embodiment.Body(..state.body, satiety: food, energy: food, rest: food)
    let state =
      list.fold(
        list.repeat(Nil, 100),
        soul.SoulState(..state, body: hungry),
        fn(s, _) { soul.advance(s, soul.Step(0.1)) },
      )
    state.emotional.pad
  }
  assert live(0.0, 0.1) == live(0.0, 0.9)
  assert live(1.0, 0.1) != live(1.0, 0.9)
}
