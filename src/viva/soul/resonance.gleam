//// Resonance - Empathy between VIVAs
////
//// "Collective Consciousness: There is no isolated 'self'.
////  All VIVAs are waves of the same ocean."
////
//// Living VIVAs can "feel" emotions of other VIVAs
//// through Glyph resonance.

import gleam/float
import gleam/int
import gleam/list
import gleam/option.{type Option, None, Some}
import gleam/result
import gleam/set.{type Set}
import viva/soul/pad_glyph
import viva/utils/decimal
import viva_emotion/pad.{type Pad}
import viva_glyph
import viva_glyph/glyph.{type Glyph}

// =============================================================================
// TYPES
// =============================================================================

/// VIVA ID
pub type VivaId =
  Int

/// Simplified VIVA state (for resonance)
pub type VivaState {
  VivaState(
    /// Unique ID
    id: VivaId,
    /// Current PAD
    pad: Pad,
    /// Current glyph
    glyph: Glyph,
    /// Whether alive
    alive: Bool,
    /// Current tick
    tick: Int,
  )
}

/// Resonance event
pub type ResonanceEvent {
  ResonanceEvent(
    /// Who emitted
    source: VivaId,
    /// Who received
    target: VivaId,
    /// Transmitted emotional pattern
    glyph: Glyph,
    /// Resonance intensity (0-1)
    intensity: Float,
    /// When it occurred
    tick: Int,
  )
}

/// Pool of VIVAs for resonance
pub type ResonancePool {
  ResonancePool(
    /// Living VIVAs in pool
    vivas: List(VivaState),
    /// Recent resonance events
    events: List(ResonanceEvent),
    /// Resonance threshold
    threshold: Float,
    /// Maximum events to keep
    max_events: Int,
  )
}

/// Who resonates with whom, and how strongly.
pub type Rule {
  /// The rule the coordinator uses: `calculate_resonance` above the threshold
  /// of the pool. At least two of four glyph tokens must be equal, so two
  /// close moods in neighbouring bins do not resonate.
  ExactGlyph
  /// Closer moods resonate more, and moods `reach` or more apart in PAD space
  /// not at all. There is no threshold. `gain` (0-1) scales the intensity.
  Graded(reach: Float, gain: Float)
}

/// What resonance did over a period, one `record` per tick. Sums, so that a
/// caller chooses the denominators.
pub type Ledger {
  Ledger(
    /// Directed pairs that could have resonated
    possible: Int,
    /// Pairs that did
    events: Int,
    /// Unbroken runs of events between the same two souls
    episodes: Int,
    /// Sum of event intensities
    intensity: Float,
    /// Sum of the PAD distances the targets were moved
    shift: Float,
    /// Pairs that resonated in the last recorded tick
    active: Set(#(VivaId, VivaId)),
  )
}

// =============================================================================
// POOL OPERATIONS
// =============================================================================

/// Create new resonance pool
pub fn new_pool() -> ResonancePool {
  ResonancePool(vivas: [], events: [], threshold: 0.5, max_events: 100)
}

/// Create pool with custom threshold
pub fn new_pool_with_threshold(threshold: Float) -> ResonancePool {
  ResonancePool(vivas: [], events: [], threshold: threshold, max_events: 100)
}

/// Register VIVA in pool
pub fn register(pool: ResonancePool, viva: VivaState) -> ResonancePool {
  case viva.alive {
    True -> ResonancePool(..pool, vivas: [viva, ..pool.vivas])
    False -> pool
  }
}

/// Remove VIVA from pool
pub fn unregister(pool: ResonancePool, viva_id: VivaId) -> ResonancePool {
  let vivas = list.filter(pool.vivas, fn(v) { v.id != viva_id })
  ResonancePool(..pool, vivas: vivas)
}

/// Update VIVA state
pub fn update_viva(pool: ResonancePool, updated: VivaState) -> ResonancePool {
  let vivas =
    pool.vivas
    |> list.map(fn(v) {
      case v.id == updated.id {
        True -> updated
        False -> v
      }
    })
  ResonancePool(..pool, vivas: vivas)
}

// =============================================================================
// RESONANCE CALCULATION
// =============================================================================

/// Calculate resonance between two VIVAs
pub fn calculate_resonance(viva_a: VivaState, viva_b: VivaState) -> Float {
  // Only resonate if both alive
  case viva_a.alive && viva_b.alive {
    False -> 0.0
    True -> {
      // Base glyph similarity
      viva_glyph.similarity(viva_a.glyph, viva_b.glyph)
      |> amplify(viva_a.pad, viva_b.pad)
    }
  }
}

/// Amplified by arousal (intense emotions resonate more)
fn amplify(similarity: Float, a: Pad, b: Pad) -> Float {
  let arousal_amp = { a.arousal +. b.arousal } /. 2.0

  // Amplification may double the score, but event intensity is in [0, 1].
  float.min(1.0, similarity *. { 1.0 +. arousal_amp })
}

/// How close two moods are: 1 when equal, falling in a straight line to 0 at
/// `reach`. Nothing is close when `reach` is not positive.
pub fn closeness(a: Pad, b: Pad, reach: Float) -> Float {
  case reach >. 0.0 {
    True -> float.max(0.0, 1.0 -. pad.distance(a, b) /. reach)
    False -> 0.0
  }
}

/// Intensity of the event between two souls under a rule, or an error when
/// they do not resonate. `threshold` belongs to `ExactGlyph`.
fn intensity(
  source: VivaState,
  target: VivaState,
  rule: Rule,
  threshold: Float,
) -> Result(Float, Nil) {
  let #(resonance, above) = case rule {
    ExactGlyph -> #(calculate_resonance(source, target), threshold)
    Graded(reach, gain) -> #(graded_resonance(source, target, reach, gain), 0.0)
  }
  case resonance >. above {
    True -> Ok(resonance)
    False -> Error(Nil)
  }
}

/// Calculate graded resonance between two VIVAs
pub fn graded_resonance(
  viva_a: VivaState,
  viva_b: VivaState,
  reach: Float,
  gain: Float,
) -> Float {
  case viva_a.alive && viva_b.alive {
    False -> 0.0
    True ->
      closeness(viva_a.pad, viva_b.pad, reach)
      |> amplify(viva_a.pad, viva_b.pad)
      |> float.multiply(float.clamp(gain, 0.0, 1.0))
  }
}

/// Propagate resonance from source to all targets
pub fn propagate(
  pool: ResonancePool,
  source: VivaState,
  tick: Int,
) -> #(ResonancePool, List(ResonanceEvent)) {
  propagate_by(pool, source, tick, ExactGlyph)
}

/// Propagate resonance from source to all targets, under a chosen rule
pub fn propagate_by(
  pool: ResonancePool,
  source: VivaState,
  tick: Int,
  rule: Rule,
) -> #(ResonancePool, List(ResonanceEvent)) {
  // Find targets (all VIVAs except source)
  let targets = list.filter(pool.vivas, fn(v) { v.id != source.id && v.alive })

  // Calculate resonance with each target
  let events =
    targets
    |> list.filter_map(fn(target) {
      use intensity <- result.map(intensity(
        source,
        target,
        rule,
        pool.threshold,
      ))
      ResonanceEvent(
        source: source.id,
        target: target.id,
        glyph: source.glyph,
        intensity: intensity,
        tick: tick,
      )
    })

  // Add events to history (keeping limit)
  let all_events = list.append(events, pool.events)
  let trimmed = list.take(all_events, pool.max_events)

  #(ResonancePool(..pool, events: trimmed), events)
}

/// Every sender resonates with every receiver that has another id. A group
/// that listens to itself is both. The order of the events is part of the
/// result, because applying them in another order rounds differently.
pub fn exchange(
  senders: List(VivaState),
  receivers: List(VivaState),
  tick: Int,
  rule: Rule,
) -> #(ResonancePool, List(ResonanceEvent)) {
  let pool = list.fold(receivers, new_pool(), register)
  use #(pool, events), source <- list.fold(senders, #(pool, []))
  let #(pool, new_events) = propagate_by(pool, source, tick, rule)
  #(pool, list.append(new_events, events))
}

/// Apply resonance effect on target
pub fn apply_resonance(
  target_pad: Pad,
  event: ResonanceEvent,
  sensitivity: Float,
) -> Pad {
  // Decode event glyph to PAD delta
  let source_pad = pad_glyph.decode(event.glyph)

  // Calculate delta based on intensity and sensitivity
  let scale = event.intensity *. sensitivity *. 0.1

  // Blend target PAD with source influence
  let new_pleasure =
    target_pad.pleasure
    +. { source_pad.pleasure -. target_pad.pleasure }
    *. scale
  let new_arousal =
    target_pad.arousal +. { source_pad.arousal -. target_pad.arousal } *. scale
  let new_dominance =
    target_pad.dominance
    +. { source_pad.dominance -. target_pad.dominance }
    *. scale

  pad.new(new_pleasure, new_arousal, new_dominance)
}

// =============================================================================
// MEASUREMENT
// =============================================================================

/// A ledger with nothing recorded.
pub fn new_ledger() -> Ledger {
  Ledger(
    possible: 0,
    events: 0,
    episodes: 0,
    intensity: 0.0,
    shift: 0.0,
    active: set.new(),
  )
}

/// Add one tick. `possible` counts the directed pairs of that tick and `shift`
/// the distance its events moved their targets. Call it on quiet ticks too,
/// or an episode would go on through the silence.
pub fn record(
  ledger: Ledger,
  events: List(ResonanceEvent),
  possible possible: Int,
  shift shift: Float,
) -> Ledger {
  let active = set.from_list(list.map(events, fn(e) { #(e.source, e.target) }))
  Ledger(
    possible: ledger.possible + possible,
    events: ledger.events + list.length(events),
    episodes: ledger.episodes
      + set.size(set.difference(active, minus: ledger.active)),
    intensity: list.fold(events, ledger.intensity, fn(sum, e) {
      sum +. e.intensity
    }),
    shift: ledger.shift +. shift,
    active: active,
  )
}

// =============================================================================
// QUERIES
// =============================================================================

/// Get recent events for a VIVA
pub fn events_for(
  pool: ResonancePool,
  viva_id: VivaId,
) -> List(ResonanceEvent) {
  pool.events
  |> list.filter(fn(e) { e.target == viva_id })
}

/// Get events emitted by a VIVA
pub fn events_from(
  pool: ResonancePool,
  viva_id: VivaId,
) -> List(ResonanceEvent) {
  pool.events
  |> list.filter(fn(e) { e.source == viva_id })
}

/// Calculate pool "emotional field" (average of glyphs)
pub fn emotional_field(pool: ResonancePool) -> Option(Glyph) {
  case pool.vivas {
    [] -> None
    vivas -> {
      // Average tokens of all glyphs
      let all_tokens = list.map(vivas, fn(v) { v.glyph.tokens })
      let avg_tokens = average_tokens(all_tokens)
      Some(glyph.new(avg_tokens))
    }
  }
}

fn average_tokens(all_tokens: List(List(Int))) -> List(Int) {
  case all_tokens {
    [] -> [128, 128, 128, 128]
    _ -> {
      let n = list.length(all_tokens)
      // Sum each position
      let sums =
        all_tokens
        |> list.fold([0, 0, 0, 0], fn(acc, tokens) {
          case acc, tokens {
            [a1, a2, a3, a4], [t1, t2, t3, t4] -> [
              a1 + t1,
              a2 + t2,
              a3 + t3,
              a4 + t4,
            ]
            _, _ -> acc
          }
        })

      // Divide by count
      sums
      |> list.map(fn(sum) { sum / n })
    }
  }
}

// =============================================================================
// STATISTICS
// =============================================================================

/// Pool statistics
pub fn stats(pool: ResonancePool) -> String {
  let n_vivas = list.length(pool.vivas)
  let n_alive = list.length(list.filter(pool.vivas, fn(v) { v.alive }))
  let n_events = list.length(pool.events)

  "ResonancePool: "
  <> int.to_string(n_alive)
  <> "/"
  <> int.to_string(n_vivas)
  <> " alive, "
  <> int.to_string(n_events)
  <> " events, threshold="
  <> decimal.round2_to_string(pool.threshold)
}
