//// Motor Imprinting - Motor patterns and reflexes
////
//// Tracks learned motor patterns during critical period.

import gleam/float
import gleam/list
import gleam/option.{type Option}
import viva/memory/imprint/types.{type ImprintEvent, MotorLearned}

// =============================================================================
// TYPES
// =============================================================================

/// Motor imprint state
pub type MotorImprint {
  MotorImprint(
    /// Learned motor patterns
    patterns: List(MotorPattern),
    /// Reflexes (stimulus -> action)
    reflexes: List(Reflex),
    /// Number of patterns learned
    pattern_count: Int,
  )
}

/// An action and its observed effect
pub type LearningInput {
  LearningInput(
    action_name: String,
    before_light: Int,
    before_sound: Int,
    before_touch: Bool,
    after_light: Int,
    after_sound: Int,
    after_touch: Bool,
    pleasure_delta: Float,
    current_tick: Int,
  )
}

/// A motor pattern
pub type MotorPattern {
  MotorPattern(
    /// Action name
    action: String,
    /// Stimulus before
    before_light: Int,
    before_sound: Int,
    before_touch: Bool,
    /// Stimulus after
    after_light: Int,
    after_sound: Int,
    after_touch: Bool,
    /// Effect (pleasure delta)
    effect: Float,
    /// Confidence
    confidence: Float,
    /// Observations
    observations: Int,
  )
}

/// A reflex (learned automatic response)
pub type Reflex {
  Reflex(
    /// Trigger stimulus
    light_threshold: Int,
    sound_threshold: Int,
    touch_required: Bool,
    /// Response action
    action: String,
    /// How often it was reinforced
    strength: Float,
  )
}

// =============================================================================
// CONSTRUCTORS
// =============================================================================

/// Create empty motor imprint
pub fn new() -> MotorImprint {
  MotorImprint(patterns: [], reflexes: [], pattern_count: 0)
}

// =============================================================================
// OPERATIONS
// =============================================================================

/// Learn a motor pattern (action -> effect)
pub fn learn(
  imprint: MotorImprint,
  action_name: String,
  before_light: Int,
  before_sound: Int,
  before_touch: Bool,
  after_light: Int,
  after_sound: Int,
  after_touch: Bool,
  pleasure_delta: Float,
  intensity: Float,
  current_tick: Int,
) -> #(MotorImprint, List(ImprintEvent)) {
  learn_with_input(
    imprint,
    LearningInput(
      action_name: action_name,
      before_light: before_light,
      before_sound: before_sound,
      before_touch: before_touch,
      after_light: after_light,
      after_sound: after_sound,
      after_touch: after_touch,
      pleasure_delta: pleasure_delta,
      current_tick: current_tick,
    ),
    intensity,
  )
}

/// Update motor patterns from an action observation and learning intensity.
pub fn learn_with_input(
  imprint: MotorImprint,
  input: LearningInput,
  intensity: Float,
) -> #(MotorImprint, List(ImprintEvent)) {
  // Check if pattern exists
  let existing =
    list.find(imprint.patterns, fn(p) { p.action == input.action_name })

  let #(new_patterns, event) = case existing {
    Ok(pattern) -> {
      // Update existing pattern
      let updated =
        MotorPattern(
          ..pattern,
          effect: { pattern.effect +. input.pleasure_delta *. intensity } /. 2.0,
          confidence: float.min(pattern.confidence +. intensity *. 0.1, 1.0),
          observations: pattern.observations + 1,
        )
      let patterns =
        list.map(imprint.patterns, fn(p) {
          case p.action == input.action_name {
            True -> updated
            False -> p
          }
        })
      #(patterns, [])
    }
    Error(_) -> {
      // New pattern
      let pattern =
        MotorPattern(
          action: input.action_name,
          before_light: input.before_light,
          before_sound: input.before_sound,
          before_touch: input.before_touch,
          after_light: input.after_light,
          after_sound: input.after_sound,
          after_touch: input.after_touch,
          effect: input.pleasure_delta,
          confidence: intensity *. 0.3,
          observations: 1,
        )
      let effect_desc = case input.pleasure_delta >. 0.0 {
        True -> "positive"
        False -> "negative"
      }
      #([pattern, ..imprint.patterns], [
        MotorLearned(action: input.action_name, effect: effect_desc),
      ])
    }
  }

  // Maybe learn reflex if strong stimulus-response
  let new_reflexes = case float.absolute_value(input.pleasure_delta) >. 0.5 {
    True ->
      maybe_add_reflex(
        imprint.reflexes,
        input.before_light,
        input.before_sound,
        input.before_touch,
        input.action_name,
        intensity,
      )
    False -> imprint.reflexes
  }

  #(
    MotorImprint(
      patterns: new_patterns,
      reflexes: new_reflexes,
      pattern_count: list.length(new_patterns),
    ),
    event,
  )
}

/// Get reflex action for stimulus
pub fn get_reflex(
  imprint: MotorImprint,
  light: Int,
  sound: Int,
  touch: Bool,
) -> Option(String) {
  imprint.reflexes
  |> list.find(fn(r) {
    light >= r.light_threshold
    && sound >= r.sound_threshold
    && { !r.touch_required || touch }
    && r.strength >. 0.5
  })
  |> option.from_result
  |> option.map(fn(r) { r.action })
}

/// Get pattern count
pub fn pattern_count(imprint: MotorImprint) -> Int {
  imprint.pattern_count
}

// =============================================================================
// HELPERS
// =============================================================================

fn maybe_add_reflex(
  reflexes: List(Reflex),
  light: Int,
  sound: Int,
  touch: Bool,
  action: String,
  intensity: Float,
) -> List(Reflex) {
  // Check if similar reflex exists
  let existing = list.find(reflexes, fn(r) { r.action == action })

  case existing {
    Ok(r) -> {
      let updated =
        Reflex(..r, strength: float.min(r.strength +. intensity *. 0.2, 1.0))
      list.map(reflexes, fn(r2) {
        case r2.action == action {
          True -> updated
          False -> r2
        }
      })
    }
    Error(_) -> {
      let reflex =
        Reflex(
          light_threshold: light / 2,
          sound_threshold: sound / 2,
          touch_required: touch,
          action: action,
          strength: intensity *. 0.3,
        )
      [reflex, ..reflexes]
    }
  }
}
