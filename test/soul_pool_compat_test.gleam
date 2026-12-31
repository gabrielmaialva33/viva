import gleam/dict
import gleam/erlang/process
import gleam/list
import gleam/option.{None, Some}
import viva/soul/momentum_pool
import viva/soul/sequential_souls
import viva/soul/soul
import viva/soul/soul_pool
import viva/types
import viva_emotion/pad
import viva_math/random

pub fn sequential_legacy_selection_and_input_order_test() {
  let config = types.default_config("sequential")
  let first = soul.init(7, config)
  let other = soul.init(2, config)
  let replacement = soul.advance(first, soul.Delta(0.5, 0.0, 0.0))
  let states = [first, other, replacement]
  let pool = sequential_souls.from_souls(states)
  let legacy: soul_pool.SequentialPool = soul_pool.sequential(states)
  assert pool == legacy
  assert dict.get(pool, 7) == Ok(replacement)

  let raise = soul.Delta(1.0, 0.0, 0.0)
  let lower = soul.Delta(-0.5, 0.0, 0.0)
  assert sequential_souls.apply_input(pool, 99, raise) == pool
  assert soul_pool.sequential_input(legacy, 99, raise) == pool

  let updated =
    pool
    |> sequential_souls.apply_input(7, raise)
    |> sequential_souls.apply_input(7, lower)
  let updated_legacy =
    legacy
    |> soul_pool.sequential_input(7, raise)
    |> soul_pool.sequential_input(7, lower)
  assert updated == updated_legacy
  assert dict.get(updated, 7)
    == Ok(replacement |> soul.advance(raise) |> soul.advance(lower))
  assert dict.get(updated, 2) == Ok(other)

  let empty = sequential_souls.from_souls([])
  assert empty == soul_pool.sequential([])
  assert sequential_souls.apply_input(empty, 7, raise) == empty
  assert sequential_souls.tick(empty, 0.1) == empty
}

pub fn sequential_legacy_tick_and_noise_streams_test() {
  let config = types.default_config("noise")
  let quiet =
    soul.init(9, types.VivaConfig(..config, noise_sigma: 0.0, seed: 9))
  let noisy =
    soul.init(2, types.VivaConfig(..config, noise_sigma: 0.05, seed: 2))
  let dead =
    soul.death_state(soul.init(
      5,
      types.VivaConfig(..config, noise_sigma: 0.05, seed: 5),
    ))
  // Share the randomly initialized sensory associations across comparisons.
  let assert [noisy, quiet, dead] =
    list.map([noisy, quiet, dead], fn(state) {
      soul.advance(state, soul.Step(0.1))
    })
  let states = [noisy, quiet, dead]
  let pool = sequential_souls.from_souls(states)
  let legacy = soul_pool.sequential(states)

  list.each([0.0, -0.1], fn(dt) {
    assert sequential_souls.tick(pool, dt) == pool
    assert soul_pool.sequential_tick(legacy, dt) == pool
  })

  let ticked = sequential_souls.tick(pool, 0.1)
  assert ticked == soul_pool.sequential_tick(legacy, 0.1)
  let reordered = sequential_souls.from_souls([dead, quiet, noisy])
  assert ticked == sequential_souls.tick(reordered, 0.1)
  let assert Ok(quiet_next) = dict.get(ticked, quiet.id)
  assert quiet_next == soul.advance(quiet, soul.Step(0.1))
  assert quiet_next.noise_seed == quiet.noise_seed

  list.each([noisy, dead], fn(state) {
    let assert Ok(next) = dict.get(ticked, state.id)
    let #(_, seed) = random.standard_normal(state.noise_seed)
    let #(_, seed) = random.standard_normal(seed)
    let #(_, seed) = random.standard_normal(seed)
    assert next == soul.advance(state, soul.Step(0.1))
    assert next.noise_seed == seed
  })
}

pub fn momentum_legacy_actor_interoperability_test() {
  let assert Ok(pool) = momentum_pool.start()
  let count_message: fn(process.Subject(Int)) -> momentum_pool.Message =
    soul_pool.Count
  assert process.call(pool, 1000, count_message) == 0
  assert momentum_pool.get_pad(pool, 1) == None
  assert momentum_pool.spawn_many(pool, 0) == []
  assert soul_pool.spawn_many(pool, -1) == []
  assert soul_pool.spawn(pool) == 1
  assert momentum_pool.spawn_many(pool, 2) == [2, 3]
  let config =
    types.VivaConfig(..types.default_config("fourth"), initial_mood: 1.0)
  assert momentum_pool.spawn_with_config(pool, config) == 4
  assert momentum_pool.get_pad(pool, 4) == Some(pad.new(1.0, 0.0, 0.0))

  momentum_pool.tick_many(pool, [3, 99, 1, 3, 2, 1], 0.1)
  let states = soul_pool.get_all_states(pool)
  assert states == momentum_pool.get_all_states(pool)
  assert dict.map_values(states, fn(_, state) { state.tick })
    == dict.from_list([#(1, 2), #(2, 1), #(3, 2), #(4, 0)])

  soul_pool.kill(pool, 2)
  momentum_pool.kill(pool, 99)
  momentum_pool.apply_delta(pool, 2, 0.5, 0.0, 0.0)
  soul_pool.apply_delta(pool, 1, 0.5, 0.0, 0.0)
  momentum_pool.apply_delta(pool, 99, 0.5, 0.0, 0.0)
  momentum_pool.apply_delta_all(pool, 0.0, 0.25, 0.0)
  momentum_pool.tick_all(pool, 1.0)

  let assert Some(dead) = momentum_pool.get_state(pool, 2)
  assert !dead.alive
  assert dead.tick == 1
  assert dead.pad == pad.neutral()
  assert dead.mood_momentum == pad.new(0.5, 0.25, 0.0)
  let assert Some(alive) = soul_pool.get_state(pool, 1)
  assert alive.pad == pad.new(0.5, 0.25, 0.0)
  assert momentum_pool.get_state(pool, 99) == None

  let states = momentum_pool.get_all_states(pool)
  assert dict.map_values(states, fn(_, state) { state.tick })
    == dict.from_list([#(1, 3), #(2, 1), #(3, 3), #(4, 1)])
  assert momentum_pool.get_all_pads(pool)
    == dict.map_values(states, fn(_, state) { state.pad })
  let snapshots: List(momentum_pool.SoulSnapshot) =
    momentum_pool.get_all_snapshots(pool)
  assert snapshots == soul_pool.get_all_snapshots(pool)
  assert list.map(snapshots, fn(snapshot) { snapshot.id })
    == list.map(dict.to_list(states), fn(pair) { pair.0 })
  let expected_alive =
    dict.to_list(states)
    |> list.filter(fn(pair) { pair.0 != 2 })
    |> list.map(fn(pair) { pair.0 })
  assert momentum_pool.list_alive(pool) == expected_alive
  assert momentum_pool.count(pool) == 3

  momentum_pool.kill_all(pool)
  assert soul_pool.count(pool) == 0
  assert momentum_pool.list_alive(pool) == []
  assert momentum_pool.get_all_states(pool) == dict.new()
  assert momentum_pool.spawn(pool) == 5

  let assert Ok(pid) = process.subject_owner(pool)
  process.unlink(pid)
  process.kill(pid)
}
