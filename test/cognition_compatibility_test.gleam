import gleam/option.{None, Some}
import gleeunit/should
import viva/infra/cognition/broker
import viva/memory/imprint
import viva/memory/narrative
import viva/soul/cognition
import viva/soul/inner_life
import viva/soul/reflexivity
import viva/soul/soul
import viva/types
import viva_emotion/pad
import viva_glyph/glyph

pub fn cognition_constructor_compatibility_test() {
  let self_model = reflexivity.new()
  let narrative = narrative.new()
  let imprint = imprint.new_default()
  let inner_life = inner_life.new()

  cognition.from_components(self_model, narrative, imprint, inner_life)
  |> should.equal(cognition.new(self_model, narrative, imprint, inner_life))
}

pub fn broker_default_constructor_compatibility_test() {
  broker.new() |> should.equal(broker.new_with_history(100))

  broker.new_with_history(0)
  |> broker.emit_insight(broker.Pleasure, broker.Increasing, 0.5)
  |> broker.recent_events(1)
  |> should.equal([])
}

pub fn broker_dimension_compatibility_test() {
  let dimension: broker.CognitiveDimension = broker.Pleasure
  broker.to_pad_dimension(dimension) |> should.equal(reflexivity.Pleasure)
  broker.to_pad_dimension(broker.Arousal) |> should.equal(reflexivity.Arousal)
  broker.to_pad_dimension(broker.Dominance)
  |> should.equal(reflexivity.Dominance)
  broker.dimension_to_string(broker.Dominance) |> should.equal("dominance")
}

pub fn broker_direction_compatibility_test() {
  let direction: broker.ChangeDirection = broker.Increasing
  broker.to_change_direction(direction) |> should.equal(reflexivity.Increasing)
  broker.to_change_direction(broker.Decreasing)
  |> should.equal(reflexivity.Decreasing)
}

pub fn broker_relation_compatibility_test() {
  let relation: broker.LinkRelation = broker.Caused
  broker.to_relation(relation) |> should.equal(narrative.Caused)
  broker.to_relation(broker.Preceded) |> should.equal(narrative.Preceded)
  broker.to_relation(broker.Associated) |> should.equal(narrative.Associated)
  broker.to_relation(broker.Contrasted) |> should.equal(narrative.Contrasted)
  broker.relation_to_string(broker.Preceded) |> should.equal("preceded")
  broker.relation_to_string(broker.Contrasted) |> should.equal("contrasted")
}

pub fn soul_sensation_compatibility_test() {
  let storage: soul.SensationInput =
    soul.SensationInput(
      light: 123,
      sound: 789,
      touch: True,
      entity: Some("guest"),
    )
  let assert soul.SensationInput(123, 789, True, Some("guest")) = storage
  let input: cognition.SensoryInput = soul.to_sensory_input(storage)
  let assert cognition.SensoryInput(123, 789, True, Some("guest")) = input

  soul.SensationInput(light: 0, sound: 0, touch: False, entity: None)
  |> soul.to_sensory_input
  |> should.equal(cognition.SensoryInput(
    light: 0,
    sound: 0,
    touch: False,
    entity: None,
  ))
}

pub fn soul_and_inner_life_initial_self_model_test() {
  let state = soul.init(1, types.default_config("compatibility"))
  let expected =
    reflexivity.from_initial(state.emotional.pad, state.current_glyph)
  state.self_model |> should.equal(expected)
  state.inner_life.self_model |> should.equal(expected)
}

pub fn initializers_preserve_distinct_defaults_test() {
  let blank = inner_life.new()
  let initial_pad = pad.new(0.5, 0.1, -0.2)
  let initial_glyph = glyph.neutral()
  let initialized = inner_life.from_initial(initial_pad, initial_glyph)

  blank.monologue |> should.equal([])
  blank.self_model.observations |> should.equal(0)
  blank.self_model.emotional_range.pleasure_min |> should.equal(-0.5)
  initialized.monologue |> should.equal(["I am beginning to exist..."])
  initialized.self_model.observations |> should.equal(1)
  initialized.self_model.emotional_center |> should.equal(initial_pad)
  initialized.self_model.emotional_range.pleasure_min |> should.equal(0.3)
}
