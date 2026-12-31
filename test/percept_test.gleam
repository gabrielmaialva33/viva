import viva/embodied/percept
import viva/embodied/sense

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
