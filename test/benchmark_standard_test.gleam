//// Tests for VIVA Standard Benchmark Suite

import gleam/list
import gleeunit/should
import viva/infra/benchmark_standard
import viva/infra/environments/cartpole
import viva/infra/environments/deterministic_rng
import viva/infra/environments/environment
import viva/infra/environments/pendulum

// =============================================================================
// ENVIRONMENT TESTS
// =============================================================================

pub fn cartpole_spec_test() {
  let spec = cartpole.spec()
  spec.name |> should.equal("CartPole-v1")
  spec.observation_dim |> should.equal(4)
  spec.action_dim |> should.equal(2)
  spec.discrete_actions |> should.equal(True)
  spec.max_episode_steps |> should.equal(500)
}

pub fn cartpole_reset_test() {
  let env = cartpole.reset(42)
  env.timestep |> should.equal(0)
  env.done |> should.equal(False)
  env.observation.dim |> should.equal(4)
}

pub fn cartpole_step_test() {
  let env = cartpole.reset(42)
  let result = cartpole.step(env, environment.Discrete(1))
  result.done |> should.equal(False)
  result.truncated |> should.equal(False)
  result.observation.dim |> should.equal(4)
}

pub fn cartpole_batch_test() {
  let batch = cartpole.create_batch(10, 42)
  batch.x |> list_length |> should.equal(10)
  batch.done |> list_length |> should.equal(10)
}

pub fn cartpole_batch_step_test() {
  let batch = cartpole.create_batch(5, 42)
  let actions = [0, 1, 0, 1, 0]
  let #(new_batch, rewards, dones) = cartpole.batch_step(batch, actions)

  new_batch.x |> list_length |> should.equal(5)
  rewards |> list_length |> should.equal(5)
  dones |> list_length |> should.equal(5)
}

pub fn pendulum_spec_test() {
  let spec = pendulum.spec()
  spec.name |> should.equal("Pendulum-v1")
  spec.observation_dim |> should.equal(3)
  spec.action_dim |> should.equal(1)
  spec.discrete_actions |> should.equal(False)
  spec.max_episode_steps |> should.equal(200)
}

pub fn pendulum_reset_test() {
  let env = pendulum.reset(42)
  env.timestep |> should.equal(0)
  env.done |> should.equal(False)
  env.observation.dim |> should.equal(3)
}

pub fn pendulum_step_test() {
  let env = pendulum.reset(42)
  let result = pendulum.step(env, environment.Continuous([0.5]))
  result.done |> should.equal(False)
  result.observation.dim |> should.equal(3)
}

pub fn pendulum_batch_test() {
  let batch = pendulum.create_batch(10, 42)
  batch.theta |> list_length |> should.equal(10)
}

// =============================================================================
// BENCHMARK CONFIG TESTS
// =============================================================================

pub fn default_config_test() {
  let config = benchmark_standard.default_config()
  config.num_envs |> should.equal(1000)
  config.population_size |> should.equal(100)
}

pub fn fast_config_test() {
  let config = benchmark_standard.fast_config()
  config.num_envs |> should.equal(100)
  config.population_size |> should.equal(50)
}

pub fn literature_baselines_test() {
  let baselines = benchmark_standard.literature_baselines()
  baselines |> list_length |> should.equal(4)
}

pub fn benchmark_rng_golden_sequence_test() {
  let sequences = [
    #(0, [
      0.270369,
      0.540738,
      0.811107,
      0.081476,
      0.351845,
      0.622214,
      0.892583,
      0.162952,
    ]),
    #(-2, [
      0.811107,
      0.540738,
      0.270369,
      0.540738,
      0.811107,
      0.081476,
      0.351845,
      0.622214,
    ]),
    #(42, [
      0.101449,
      0.896302,
      0.642319,
      0.436908,
      0.182925,
      0.977747,
      0.723826,
      0.518353,
    ]),
    #(9_223_372_036_854_775_807, [
      0.271168,
      0.541537,
      0.811906,
      0.082275,
      0.352644,
      0.623013,
      0.893382,
      0.163751,
    ]),
    #(-9_223_372_036_854_775_808, [
      0.541537,
      0.271168,
      0.381343,
      0.635326,
      0.889309,
      0.143292,
      0.397275,
      0.651258,
    ]),
    #(18_446_744_073_709_551_616, [
      0.812705,
      0.083074,
      0.353443,
      0.623812,
      0.894181,
      0.16455,
      0.434919,
      0.705288,
    ]),
  ]
  list.each(sequences, fn(entry) {
    let #(seed, expected) = entry
    list.index_map(expected, fn(_, offset) {
      deterministic_rng.draw(seed + offset)
    })
    |> should.equal(expected)
  })
}

pub fn cartpole_golden_sequence_test() {
  let sequences = [
    #(
      0,
      [-0.0229631, -0.014815499999999999],
      [0.004073800000000005, 0.012221400000000006],
      [0.031110700000000005, 0.0392583],
      [-0.041852400000000005, -0.0337048],
    ),
    #(
      -2,
      [0.031110700000000005, 0.031110700000000005],
      [0.004073800000000005, -0.041852400000000005],
      [-0.0229631, -0.014815499999999999],
      [0.004073800000000005, 0.012221400000000006],
    ),
    #(
      18_446_744_073_709_551_616,
      [0.0312705, 0.039418100000000005],
      [-0.0416926, -0.033545000000000005],
      [-0.0146557, -0.0065081],
      [0.012381200000000004, 0.020528800000000003],
    ),
  ]
  let initial = cartpole.create_batch(2, 42)
  let finished = cartpole.CartPoleBatch(..initial, done: [True, True])
  list.each(sequences, fn(entry) {
    let #(seed, x, x_dot, theta, theta_dot) = entry
    let assert [x0, ..] = x
    let assert [x_dot0, ..] = x_dot
    let assert [theta0, ..] = theta
    let assert [theta_dot0, ..] = theta_dot

    cartpole.reset(seed).state
    |> should.equal(cartpole.CartPoleState(x0, x_dot0, theta0, theta_dot0))

    let expected =
      cartpole.CartPoleBatch(
        x: x,
        x_dot: x_dot,
        theta: theta,
        theta_dot: theta_dot,
        done: [False, False],
        timesteps: [0, 0],
        returns: [0.0, 0.0],
      )
    cartpole.create_batch(2, seed) |> should.equal(expected)
    cartpole.batch_reset(finished, seed) |> should.equal(expected)
  })
}

pub fn pendulum_golden_sequence_test() {
  let sequences = [
    #(0, [-1.4428129065799997, 1.9547412802600002], [
      0.0814760000000001,
      -0.837048,
    ]),
    #(-2, [1.9547412802600002, -1.4428129065799997], [
      0.0814760000000001,
      0.0814760000000001,
    ]),
    #(18_446_744_073_709_551_616, [1.9647818019, -0.9208440112599999], [
      -0.833852,
      0.24762400000000007,
    ]),
  ]
  let initial = pendulum.create_batch(2, 42)
  let finished = pendulum.PendulumBatch(..initial, done: [True, True])
  list.each(sequences, fn(entry) {
    let #(seed, theta, theta_dot) = entry
    let assert [theta0, ..] = theta
    let assert [theta_dot0, ..] = theta_dot

    pendulum.reset(seed).state
    |> should.equal(pendulum.PendulumState(theta0, theta_dot0))

    let expected =
      pendulum.PendulumBatch(
        theta: theta,
        theta_dot: theta_dot,
        done: [False, False],
        timesteps: [0, 0],
        returns: [0.0, 0.0],
      )
    pendulum.create_batch(2, seed) |> should.equal(expected)
    pendulum.batch_reset(finished, seed) |> should.equal(expected)
  })
}

// =============================================================================
// HELPERS
// =============================================================================

fn list_length(lst: List(a)) -> Int {
  list_length_loop(lst, 0)
}

fn list_length_loop(lst: List(a), acc: Int) -> Int {
  case lst {
    [] -> acc
    [_, ..rest] -> list_length_loop(rest, acc + 1)
  }
}
