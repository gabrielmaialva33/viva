//// The experiments of `viva/experiments`, cut into jobs that a browser can
//// run. Protocol, statistics and CSV lines are the ones of the command line.

import gleam/list
import gleam/result
import viva/experiments/module_ablation.{
  type Arm, type Modules, type Plan, type Run, Plan, Run,
} as protocol
import viva/utils/seeds

/// `gleam run -- healing --seeds=40 --first-seed=201`
const healing_plan =
  Plan(
    first_seed: 201,
    seeds: 40,
    field_seconds: 3600,
    souls: 8,
    danger_ends: False,
    harm_chance: 0.05,
  )

/// `gleam run -- modules --seeds=20 --seconds=1800 --souls=8 --first-seed=1`
const modules_plan =
  Plan(
    first_seed: 1,
    seeds: 20,
    field_seconds: 1800,
    souls: 8,
    danger_ends: False,
    harm_chance: 0.05,
  )

/// `gleam run -- lives --seeds=160 --first-seed=301`
const lives_plan =
  Plan(
    first_seed: 301,
    seeds: 160,
    field_seconds: 1800,
    souls: 8,
    danger_ends: False,
    harm_chance: 0.05,
  )

const legacies = [0, 32]

/// The same seed, or one in range if it is not good (`viva/utils/seeds`).
fn good(seed: Int) -> Int {
  seeds.bring_within(seed, seeds.last_of_group)
}

fn at(items: List(a), index: Int, default: a) -> a {
  list.drop(items, index) |> list.first |> result.unwrap(default)
}

fn healing_world(index: Int) -> #(String, Plan) {
  at(protocol.healing_worlds(healing_plan), index, #("", healing_plan))
}

/// World 0 to 3 as in the report. Condition 0 is without healing, 1 with it,
/// 2 cannot tell places apart.
pub fn healing_run(world: Int, condition: Int, seed: Int) -> Run {
  protocol.measure(
    healing_world(world).1,
    good(seed),
    healing_modules(condition),
  )
}

pub fn healing_modules(condition: Int) -> Modules {
  at(protocol.healing_conditions, condition, protocol.control)
}

/// `runs` in the order of the seeds, for each seed the three conditions.
pub fn healing_csv(world: Int, runs: List(Run)) -> List(String) {
  protocol.healing_rows(healing_world(world).0, runs)
}

/// Condition 0 to 15 is the factorial, all modules off first; 16 is the
/// control that cannot tell places apart.
pub fn modules_run(condition: Int, seed: Int) -> Run {
  protocol.measure(modules_plan, good(seed), modules_of(condition))
}

pub fn modules_of(condition: Int) -> Modules {
  at(protocol.conditions(), condition, protocol.control)
}

pub fn modules_csv(runs: List(Run)) -> List(String) {
  protocol.module_rows(runs)
}

/// One seed in every arm: same and swapped world, each with every legacy.
pub fn lives_run(seed: Int) -> List(#(Arm, Run)) {
  protocol.lives(lives_plan, legacies, good(seed))
}

pub fn lives_csv(results: List(#(Arm, Run))) -> List(String) {
  protocol.lives_rows(legacies, results)
}

/// The order in which the statistics add the runs of one seed.
pub fn order(conditions: List(Modules)) -> List(Modules) {
  protocol.jobs(Plan(..healing_plan, seeds: 1), conditions)
  |> list.map(fn(job) { job.1 })
}

/// A run measured elsewhere, for the same statistics.
pub fn run(
  seed: Int,
  modules: Modules,
  metrics: List(#(String, Float)),
) -> Run {
  Run(seed:, modules:, metrics:)
}

/// Pleasure per second after the blows, first soul and mean of the others.
pub fn twin(seed: Int, healing: Bool, hurt: Bool) -> List(#(Float, Float)) {
  let modules = case healing {
    True -> healing_modules(1)
    False -> healing_modules(0)
  }
  protocol.trauma_trace(good(seed), modules, hurt)
}
