import gleam/int
import gleam/list
import viva/embodied/percept
import viva/embodied/sense

type TimeUnit {
  Second
  Native
}

@external(erlang, "erlang", "convert_time_unit")
fn convert_time_unit(time: Int, from: TimeUnit, to: TimeUnit) -> Int

/// The time feature should change hourly, not once per 3600 native units.
pub fn temporal_memory_tracks_hours_test() {
  let empty = percept.empty_percept()
  let at = fn(seconds) {
    percept.to_memory_vector(
      percept.Percept(
        ..empty,
        timestamp: convert_time_unit(seconds, Second, Native),
      ),
    )
  }
  assert at(0) == at(1)
  assert at(0) != at(3600)
  assert at(0) == at(86_400)
}

/// A visual percept is identical to itself; comparison order is immaterial.
pub fn symmetric_percept_similarity_test() {
  let thought = sense.Thought("", sense.neutral_emotion(), sense.Observe)
  let first =
    percept.visual_percept(
      sense.empty_vision(),
      sense.empty_reading(),
      thought,
      "a",
    )
  let second =
    percept.Percept(
      ..first,
      thought: sense.Thought(..thought, emotion: sense.Emotion(0.0, 0.8, 1.0)),
    )
  assert percept.calculate_novelty(first, [first]) == 0.0
  assert percept.percept_similarity(first, second) <. 1.0
  assert percept.percept_similarity(first, second)
    == percept.percept_similarity(second, first)
}

pub fn memory_vector_preserves_component_order_and_exact_weights_test() {
  let text = "text to remember"
  let emotion = sense.Emotion(-0.2, 0.7, 0.4)
  let thought = sense.Thought("", emotion, sense.Observe)
  let reading = sense.Reading(..sense.empty_reading(), text: text)
  let visual =
    percept.visual_percept(sense.empty_vision(), reading, thought, "a")
  let input =
    percept.Percept(
      ..visual,
      attention: percept.CodeAnalysis,
      timestamp: convert_time_unit(7200, Second, Native),
    )

  let phases =
    reference_vector(fn(i) { 2.0 *. pi() *. int.to_float(i) /. 512.0 })
  let attention_vector = reference_noise(1)
  let emotion_vector =
    list.map(phases, fn(phase) {
      emotion.valence
      *. sin(phase)
      +. emotion.arousal
      *. cos(phase *. 2.0)
      +. emotion.dominance
      *. sin(phase *. 3.0)
    })
    |> normalize()
  let content_vector = reference_noise(hash_text(text))
  let hour_phase = 2.0 /. 24.0 *. 2.0 *. pi()
  let time_vector =
    list.map(phases, fn(phase) { sin(hour_phase +. phase) }) |> normalize()

  let expected =
    list.map2(attention_vector, emotion_vector, fn(a, e) {
      a *. 0.3 +. e *. 0.3
    })
    |> list.map2(content_vector, fn(ae, c) { ae +. c *. 0.3 })
    |> list.map2(time_vector, fn(aec, t) { aec +. t *. 0.1 })
    |> normalize()

  let to_bits = fn(vector) { list.map(vector, fn(value) { <<value:float>> }) }
  assert to_bits(percept.to_memory_vector(input)) == to_bits(expected)
}

fn reference_vector(value: fn(Int) -> Float) -> List(Float) {
  int.range(0, 512, [], fn(acc, i) { [value(i), ..acc] })
  |> list.reverse()
}

fn reference_noise(seed: Int) -> List(Float) {
  reference_vector(fn(i) {
    let x = { seed * 1_103_515_245 + i * 12_345 } % 2_147_483_648
    int.to_float(x) /. 2_147_483_648.0 *. 2.0 -. 1.0
  })
  |> normalize()
}

fn normalize(values: List(Float)) -> List(Float) {
  let norm = sqrt(list.fold(values, 0.0, fn(acc, x) { acc +. x *. x }))
  list.map(values, fn(x) { x /. norm })
}

@external(erlang, "erlang", "phash2")
fn hash_text(text: String) -> Int

@external(erlang, "math", "sqrt")
fn sqrt(x: Float) -> Float

@external(erlang, "math", "pi")
fn pi() -> Float

@external(erlang, "math", "sin")
fn sin(x: Float) -> Float

@external(erlang, "math", "cos")
fn cos(x: Float) -> Float
