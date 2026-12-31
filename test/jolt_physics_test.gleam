//// Basic physics through the Jolt NIF. Skipped unless `make jolt copy-nifs`
//// has put `libviva_jolt.so` in place.

import gleam/float
import gleam/list
import gleeunit/should
import nif_guard
import viva/lifecycle/jolt

const dt = 0.016666666666666666

fn close(actual: Float, expected: Float, tolerance: Float) -> Nil {
  float.loosely_equals(actual, with: expected, tolerating: tolerance)
  |> should.be_true
}

fn world_with_floor() -> #(jolt.World, jolt.BodyId) {
  let world = jolt.world_new()
  let floor =
    jolt.create_box(
      world,
      jolt.vec3(0.0, -1.0, 0.0),
      jolt.vec3(50.0, 1.0, 50.0),
      jolt.Static,
    )
  #(world, floor)
}

pub fn jolt_free_fall_follows_gravity_test() {
  use <- nif_guard.require_jolt
  let world = jolt.world_new()
  let ball =
    jolt.create_sphere(world, jolt.vec3(0.0, 100.0, 0.0), 0.5, jolt.Dynamic)
  jolt.step_n(world, 60, dt) |> should.equal(60)

  // Ideal fall after one second: 4.905 m, at 9.81 m/s.
  let assert Ok(state) = jolt.get_state(world, ball)
  close(100.0 -. state.position.y, 4.905, 0.2)
  close(state.velocity.y, -9.81, 0.4)
}

pub fn jolt_sphere_lands_and_reports_contact_test() {
  use <- nif_guard.require_jolt
  let #(world, floor) = world_with_floor()
  let ball =
    jolt.create_sphere(world, jolt.vec3(0.0, 3.0, 0.0), 0.5, jolt.Dynamic)
  jolt.has_contacts(world) |> should.be_false
  let _ = jolt.step_n(world, 600, dt)

  let assert Ok(position) = jolt.get_position(world, ball)
  close(position.y, 0.5, 0.05)
  jolt.is_active(world, ball) |> should.be_false

  let assert Ok(contact) =
    jolt.get_contacts(world)
    |> list.find(fn(event) { event.event_type == jolt.ContactAdded })
  [contact.body1, contact.body2]
  |> list.all(fn(body) { body == floor || body == ball })
  |> should.be_true
  close(float.absolute_value(contact.normal.y), 1.0, 0.01)
  jolt.has_contacts(world) |> should.be_false
}

pub fn jolt_raycast_hits_wall_test() {
  use <- nif_guard.require_jolt
  let world = jolt.world_new()
  let wall =
    jolt.create_box(
      world,
      jolt.vec3(10.0, 5.0, 0.0),
      jolt.vec3(1.0, 5.0, 5.0),
      jolt.Static,
    )
  jolt.optimize(world)

  let origin = jolt.vec3(0.0, 5.0, 0.0)
  let assert jolt.Hit(hit) =
    jolt.cast_ray(world, origin, jolt.vec3(20.0, 0.0, 0.0))
  hit.body |> should.equal(wall)
  close(hit.fraction, 0.45, 0.001)
  jolt.cast_ray(world, origin, jolt.vec3(-20.0, 0.0, 0.0))
  |> should.equal(jolt.Miss)
}

pub fn jolt_weightless_and_kinematic_bodies_test() {
  use <- nif_guard.require_jolt
  let world = jolt.world_new()
  let ball =
    jolt.create_sphere(world, jolt.vec3(0.0, 5.0, 0.0), 0.5, jolt.Dynamic)
  jolt.set_gravity_factor(world, ball, 0.0) |> should.be_true
  let character =
    jolt.create_capsule(
      world,
      jolt.vec3(5.0, 2.0, 0.0),
      0.9,
      0.4,
      jolt.Kinematic,
    )
  jolt.move_kinematic_to(world, character, jolt.vec3(5.0, 2.0, 3.0), dt)
  |> should.be_true
  let _ = jolt.step(world, dt)

  let assert Ok(floating) = jolt.get_position(world, ball)
  close(floating.y, 5.0, 0.0001)
  let assert Ok(moved) = jolt.get_position(world, character)
  close(moved.z, 3.0, 0.001)
}

pub fn jolt_unknown_body_is_an_error_test() {
  use <- nif_guard.require_jolt
  let world = jolt.world_new()
  jolt.get_position(world, jolt.BodyId(7)) |> should.equal(Error(Nil))
  jolt.set_position(world, jolt.BodyId(7), jolt.vec3_zero())
  |> should.be_false
}
