//// The telemetry world: every soul observed in a tick is one body.

import gleam/dict
import gleam/erlang/process
import gleam/list
import gleam/option.{None, Some}
import gleam/string
import viva/embodied/embodiment
import viva/infra/supervisor
import viva/infra/telemetry/metrics
import viva/infra/telemetry/server
import viva/infra/telemetry/soul_world
import viva/infra/telemetry/world_json
import viva/memory/imprint
import viva/memory/world
import viva/soul/soul
import viva/types
import viva_emotion/pad
import viva_glyph/glyph
import viva_tensor/tensor

fn start(souls: Int) {
  let assert Ok(broadcaster) = server.start_broadcaster()
  let assert Ok(sup) = supervisor.start_with_broadcaster(broadcaster)
  list.each(list.repeat(Nil, souls), fn(_) { supervisor.spawn_viva(sup) })
  #(sup, broadcaster)
}

/// get_state answers only after the tick, and so after its telemetry.
fn tick(sup) {
  supervisor.global_tick(sup, 0.1)
  supervisor.get_state(sup)
}

fn current_world(broadcaster) {
  process.call(broadcaster, 1000, server.GetWorld)
}

fn member(state: supervisor.SupervisorState, id: Int) {
  let assert Ok(subject) = dict.get(state.souls, id)
  subject
}

fn body_of(world: world.World, id: Int) {
  let assert Ok(body) = dict.get(world.bodies, id)
  body
}

pub fn tick_publishes_each_soul_as_a_body_test() {
  let #(sup, broadcaster) = start(2)
  assert current_world(broadcaster) == None
  let state = tick(sup)
  let assert Some(first) = current_world(broadcaster)
  assert first.tick == 0
  assert dict.keys(first.bodies) == [1, 2]

  list.each([1, 2], fn(id) {
    let pad = soul.get_pad(member(state, id))
    let needs = soul.get_body(member(state, id))
    let body = body_of(first, id)
    let assert [p, a, d, intensity] = tensor.to_list(body.position)
    assert [p, a, d] == [pad.pleasure, pad.arousal, pad.dominance]
    assert intensity >=. 0.0 && intensity <=. 1.0
    assert body.shape.vector == body.position
    assert body.energy == needs.energy
    assert body.sleeping == { needs.activity == embodiment.Sleeping }
  })

  let _ = tick(sup)
  let assert Some(second) = current_world(broadcaster)
  assert second.tick == 1
  process.send(sup, supervisor.Stop)
}

fn soul_at(mood: pad.Pad, life: Int) {
  let snapshot =
    types.VivaSnapshot(
      id: 1,
      pad: mood,
      glyph: glyph.neutral(),
      alive: True,
      tick: 0,
      life_number: life,
      age: 0.0,
    )
  dict.from_list([#(1, #(snapshot, embodiment.new()))])
}

pub fn velocity_is_the_change_of_mood_within_a_life_test() {
  let calm = soul_world.project(soul_at(pad.neutral(), 1), 0, 0.5, None)
  let mood = pad.new(0.5, 0.0, 0.0)
  let moved = soul_world.project(soul_at(mood, 1), 1, 0.5, Some(calm))
  let reborn = soul_world.project(soul_at(mood, 2), 1, 0.5, Some(calm))
  let still = [0.0, 0.0, 0.0, 0.0]
  assert tensor.to_list(body_of(calm, 1).velocity) == still
  assert tensor.to_list(body_of(moved, 1).velocity) == [1.0, 0.0, 0.0, 1.0]
  assert tensor.to_list(body_of(reborn, 1).velocity) == still
}

/// What /api/world,/api/metrics and /api/graph serialize from that world.
pub fn published_world_fills_the_endpoints_test() {
  let #(sup, broadcaster) = start(3)
  let _ = tick(sup)
  let _ = tick(sup)
  let assert Some(published) = current_world(broadcaster)
  let summary = metrics.collect(published)
  assert summary.total_bodies == 3
  assert summary.island_count > 0
  assert summary.min_energy >. 0.0
  assert string.contains(
    world_json.world_to_string(published),
    "\"body_count\":3",
  )
  process.send(sup, supervisor.Stop)
}

/// Watching must not change the watched. Imprints are left out because they
/// hold random vectors, different in every run with or without telemetry.
pub fn telemetry_leaves_the_souls_unchanged_test() {
  let #(watched, _) = start(2)
  let assert Ok(alone) = supervisor.start_without_telemetry()
  list.each([1, 2], fn(_) { supervisor.spawn_viva(alone) })
  let after_ticks = fn(sup) {
    list.each(list.repeat(Nil, 20), fn(_) { tick(sup) })
    let state = supervisor.get_state(sup)
    list.map([1, 2], fn(id) {
      let lived = soul.get_state(member(state, id))
      soul.SoulState(..lived, imprint: imprint.new_default())
    })
  }
  assert after_ticks(watched) == after_ticks(alone)
  process.send(watched, supervisor.Stop)
  process.send(alone, supervisor.Stop)
}

pub fn subscriber_receives_the_world_test() {
  let #(sup, broadcaster) = start(1)
  let inbox = process.new_subject()
  process.send(broadcaster, server.Subscribe(inbox))
  let _ = tick(sup)
  let assert Ok(souls) = process.receive(inbox, 1000)
  assert string.contains(souls, "\"alive_count\":1")
  let assert Ok(world) = process.receive(inbox, 1000)
  assert string.contains(world, "\"body_count\":1")
  process.send(sup, supervisor.Stop)
}
