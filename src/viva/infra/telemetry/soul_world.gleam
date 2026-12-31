//// Soul World
////
//// Read-only view of the living souls as a memory/world, for the telemetry
//// endpoints. Each soul is one body in PAD + intensity space. Nothing here
//// feeds back into the souls.

import gleam/dict.{type Dict}
import gleam/float
import gleam/int
import gleam/list
import gleam/option.{type Option, None, Some}
import viva/embodied/embodiment
import viva/memory/body.{type Body}
import viva/memory/hrr
import viva/memory/world.{type World, World, WorldConfig}
import viva/types.{type VivaId, type VivaSnapshot}
import viva_emotion/pad.{type Pad}
import viva_tensor/tensor

/// Pleasure, arousal, dominance and intensity
const dimensions = 4

/// Place the souls observed in one tick.
/// Velocity is the change of position per simulated second since `previous`,
/// so it is zero in the first frame of a life.
pub fn project(
  souls: Dict(VivaId, #(VivaSnapshot, embodiment.Body)),
  tick: Int,
  dt: Float,
  previous: Option(World),
) -> World {
  let before = case previous {
    Some(world) -> world.bodies
    None -> dict.new()
  }
  let bodies =
    dict.map_values(souls, fn(id, soul) {
      let #(snapshot, needs) = soul
      to_body(snapshot, needs) |> with_velocity(dict.get(before, id), dt)
    })

  World(
    ..world.new_with_config(
      WorldConfig(..world.viva_config(), hrr_dims: dimensions),
    ),
    bodies: bodies,
    next_id: list.fold(dict.keys(bodies), 0, int.max) + 1,
    tick: tick,
  )
  |> world.update_islands
}

/// The shape is the position itself, so similarity compares feelings.
/// Souls move by their own dynamics, not by the forces of this world.
fn to_body(snapshot: VivaSnapshot, needs: embodiment.Body) -> Body {
  let shape = hrr.from_list(position(snapshot.pad))
  let placed =
    body.new(
      snapshot.id,
      body.BodyConfig(
        position: shape.vector,
        shape: shape,
        motion_type: body.Kinematic,
        label: "VIVA-"
          <> int.to_string(snapshot.id)
          <> " life "
          <> int.to_string(snapshot.life_number),
      ),
    )
  body.Body(
    ..placed,
    energy: needs.energy,
    sleeping: needs.activity == embodiment.Sleeping,
  )
}

/// Intensity is the distance from neutral, capped at one, as viva_emotion does
/// for the confidence of an emotion.
fn position(pad: Pad) -> List(Float) {
  [
    pad.pleasure,
    pad.arousal,
    pad.dominance,
    float.min(pad.distance(pad, pad.neutral()), 1.0),
  ]
}

/// The label names the life: a reborn soul did not travel from its old mood.
fn with_velocity(now: Body, before: Result(Body, Nil), dt: Float) -> Body {
  case before {
    Ok(then) if then.label == now.label && dt >. 0.0 ->
      list.map2(
        tensor.to_list(now.position),
        tensor.to_list(then.position),
        fn(a, b) { { a -. b } /. dt },
      )
      |> tensor.from_list
      |> body.set_velocity(now, _)
    _ -> now
  }
}
