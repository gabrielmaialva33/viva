//// One OTP actor managing a batch of lightweight PAD/momentum states.
////
//// The public constructors remain in `viva/soul/soul_pool`.

import gleam/dict.{type Dict}
import gleam/erlang/process.{type Subject}
import gleam/option.{type Option}
import gleam/otp/actor
import viva/soul/soul_pool
import viva/types.{type VivaConfig, type VivaId}
import viva_emotion/pad.{type Pad}

pub type SoulState =
  soul_pool.SoulState

pub type PoolState =
  soul_pool.PoolState

pub type Message =
  soul_pool.Message

pub type SoulSnapshot =
  soul_pool.SoulSnapshot

pub fn start() -> Result(Subject(Message), actor.StartError) {
  soul_pool.start()
}

pub fn spawn(pool: Subject(Message)) -> VivaId {
  soul_pool.spawn(pool)
}

pub fn spawn_with_config(pool: Subject(Message), config: VivaConfig) -> VivaId {
  soul_pool.spawn_with_config(pool, config)
}

pub fn spawn_many(pool: Subject(Message), count: Int) -> List(VivaId) {
  soul_pool.spawn_many(pool, count)
}

pub fn kill(pool: Subject(Message), id: VivaId) -> Nil {
  soul_pool.kill(pool, id)
}

pub fn kill_all(pool: Subject(Message)) -> Nil {
  soul_pool.kill_all(pool)
}

pub fn tick_all(pool: Subject(Message), dt: Float) -> Nil {
  soul_pool.tick_all(pool, dt)
}

pub fn tick_many(pool: Subject(Message), ids: List(VivaId), dt: Float) -> Nil {
  soul_pool.tick_many(pool, ids, dt)
}

pub fn get_all_pads(pool: Subject(Message)) -> Dict(VivaId, Pad) {
  soul_pool.get_all_pads(pool)
}

pub fn get_all_states(pool: Subject(Message)) -> Dict(VivaId, SoulState) {
  soul_pool.get_all_states(pool)
}

pub fn get_all_snapshots(pool: Subject(Message)) -> List(SoulSnapshot) {
  soul_pool.get_all_snapshots(pool)
}

pub fn get_pad(pool: Subject(Message), id: VivaId) -> Option(Pad) {
  soul_pool.get_pad(pool, id)
}

pub fn get_state(pool: Subject(Message), id: VivaId) -> Option(SoulState) {
  soul_pool.get_state(pool, id)
}

pub fn apply_delta(
  pool: Subject(Message),
  id: VivaId,
  dp: Float,
  da: Float,
  dd: Float,
) -> Nil {
  soul_pool.apply_delta(pool, id, dp, da, dd)
}

pub fn apply_delta_all(
  pool: Subject(Message),
  dp: Float,
  da: Float,
  dd: Float,
) -> Nil {
  soul_pool.apply_delta_all(pool, dp, da, dd)
}

pub fn count(pool: Subject(Message)) -> Int {
  soul_pool.count(pool)
}

pub fn list_alive(pool: Subject(Message)) -> List(VivaId) {
  soul_pool.list_alive(pool)
}
