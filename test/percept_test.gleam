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
