//// Memory - The Karma Bank
////
//// 3-level memory system:
//// 1. Local - dies with VIVA
//// 2. Transcendent - survives Big Bounce
//// 3. Collective - eternal in Creator
////
//// DRE = Karma: intense emotional actions are "karmic weight"

import gleam/float
import gleam/int
import gleam/list
import gleam/option.{type Option, None, Some}
import viva/soul/pad_glyph
import viva_emotion/pad.{type Pad}
import viva_glyph
import viva_glyph/glyph.{type Glyph}

// =============================================================================
// TYPES
// =============================================================================

/// Glyph-based memory
pub type GlyphMemory {
  GlyphMemory(
    /// Unique ID
    id: Int,
    /// Emotional state (4 tokens)
    glyph: Glyph,
    /// Context also as glyph
    context_glyph: Glyph,
    /// Emotional trajectory (derivative)
    trajectory: Option(Glyph),
    /// Karmic weight (DRE score)
    karma_weight: Float,
    /// Which life created it
    life_number: Int,
    /// Creation tick
    created_at: Int,
    /// Access counter (spaced repetition)
    access_count: Int,
    /// Bank clock when it was created, in simulated seconds
    felt_at: Float,
    /// Whether it records a blow
    painful: Bool,
  )
}

/// Memory levels
pub type MemoryLevel {
  /// Local memory - dies with VIVA
  Local(memory: GlyphMemory)
  /// Transcendent memory - survives Big Bounce
  Transcendent(memory: GlyphMemory, dre_score: Float)
  /// Collective memory - shared with Creator
  Collective(glyph: Glyph, source_count: Int, archetype_id: Option(Int))
}

/// Karma Bank (memories of a life)
pub type KarmaBank {
  KarmaBank(
    /// All memories
    memories: List(GlyphMemory),
    /// Total accumulated karma
    total_karma: Float,
    /// Clear light proximity (0-1)
    clear_light_proximity: Float,
    /// Next memory ID
    next_id: Int,
    /// Current life
    life_number: Int,
    /// Current tick
    tick: Int,
    /// Simulated seconds lived, so forgetting ignores the tick rate
    clock: Float,
  )
}

/// What the past felt like in a context, evoked as one emotion.
pub type Recollection {
  Recollection(
    /// Remembered emotion, weighted by karma and freshness
    feeling: Pad,
    /// Amount of evidence behind it (0-1), fading once evoked
    confidence: Float,
    /// The part that comes from blows, before fading
    pain: Trace,
    /// Everything else lived there, before fading
    other: Trace,
  )
}

/// A mean feeling and the memory weight behind it.
pub type Trace {
  Trace(feeling: Pad, weight: Float)
}

/// Memories a life can hold; beyond this the weakest one is forgotten.
pub const capacity: Int = 512

/// Seconds until a memory weighs half as much.
const half_weight_after = 3600.0

/// Time constant, in seconds, of an evoked feeling.
const fade_time = 600.0

/// Share of context tokens that must match before a memory is evoked.
const min_context_match = 0.5

/// Query for memory search
pub type GlyphQuery {
  GlyphQuery(
    /// Emotional glyph to search
    glyph: Glyph,
    /// Context to search
    context_glyph: Glyph,
  )
}

// =============================================================================
// KARMA BANK OPERATIONS
// =============================================================================

/// Create new KarmaBank
pub fn new(life_number: Int) -> KarmaBank {
  KarmaBank(
    memories: [],
    total_karma: 0.0,
    clear_light_proximity: 0.0,
    next_id: 1,
    life_number: life_number,
    tick: 0,
    clock: 0.0,
  )
}

/// Create KarmaBank with inherited memories (Big Bounce)
pub fn from_transcendent(
  life_number: Int,
  inherited: List(GlyphMemory),
  mood_carryover: Float,
) -> KarmaBank {
  // The new life counts from zero, so nothing inherited can be in its future.
  let memories =
    inherited
    |> list.map(fn(m) {
      GlyphMemory(
        ..m,
        access_count: 0,
        felt_at: float.min(m.felt_at, 0.0),
        created_at: int.min(m.created_at, 0),
      )
    })

  let initial_karma =
    memories
    |> list.fold(0.0, fn(acc, m) { acc +. m.karma_weight })
    |> fn(k) { k *. mood_carryover }

  KarmaBank(
    memories: memories,
    total_karma: initial_karma,
    clear_light_proximity: mood_carryover *. 0.1,
    // Selection preserves ids, not a contiguous prefix of the previous life.
    next_id: list.fold(memories, 1, fn(next, m) { int.max(next, m.id + 1) }),
    life_number: life_number,
    tick: 0,
    clock: 0.0,
  )
}

/// The `count` strongest memories, dated as the next life will see them: birth
/// is time zero, so they keep their age and old wounds do not reopen.
pub fn legacy(bank: KarmaBank, count: Int) -> List(GlyphMemory) {
  bank.memories
  |> list.map(fn(m) { #(m, strength(m, bank.clock)) })
  |> list.sort(fn(a, b) { float.compare(b.1, a.1) })
  |> list.take(int.min(count, capacity))
  |> list.map(fn(pair) {
    GlyphMemory(
      ..pair.0,
      felt_at: { pair.0 }.felt_at -. bank.clock,
      created_at: { pair.0 }.created_at - bank.tick,
    )
  })
  // A bank is kept newest first.
  |> list.sort(fn(a, b) { int.compare(b.id, a.id) })
}

/// Store new memory, forgetting the weakest one when the bank is full
pub fn store(
  bank: KarmaBank,
  g: Glyph,
  context_g: Glyph,
  trajectory: Option(Glyph),
  intensity: Float,
) -> KarmaBank {
  remember(bank, g, context_g, trajectory, intensity, painful: False)
}

/// Store a memory, saying whether it records a blow.
pub fn remember(
  bank: KarmaBank,
  g: Glyph,
  context_g: Glyph,
  trajectory: Option(Glyph),
  intensity: Float,
  painful painful: Bool,
) -> KarmaBank {
  // Calculate karmic weight based on intensity
  let karma_weight = calculate_karma(intensity)

  let memory =
    GlyphMemory(
      id: bank.next_id,
      glyph: g,
      context_glyph: context_g,
      trajectory: trajectory,
      karma_weight: karma_weight,
      life_number: bank.life_number,
      created_at: bank.tick,
      access_count: 0,
      felt_at: bank.clock,
      painful: painful,
    )

  KarmaBank(
    ..bank,
    memories: forget_weakest([memory, ..bank.memories], bank.clock),
    total_karma: bank.total_karma +. karma_weight,
    next_id: bank.next_id + 1,
  )
}

fn forget_weakest(
  memories: List(GlyphMemory),
  clock: Float,
) -> List(GlyphMemory) {
  case list.length(memories) > capacity, memories {
    True, [first, ..rest] -> {
      let #(weakest, _) =
        list.fold(rest, #(first.id, strength(first, clock)), fn(best, m) {
          let s = strength(m, clock)
          // On a tie the older memory goes; the list is newest first.
          case s <=. best.1 {
            True -> #(m.id, s)
            False -> best
          }
        })
      list.filter(memories, fn(m) { m.id != weakest })
    }
    _, _ -> memories
  }
}

/// Karma discounted by a power law of age: old wounds fade, but slowly.
fn strength(memory: GlyphMemory, clock: Float) -> Float {
  let age = float.max(0.0, clock -. memory.felt_at)
  memory.karma_weight /. { 1.0 +. age /. half_weight_after }
}

/// Evoke what the past felt like in a context. `None` when nothing matches.
/// Only soul memories qualify, because their glyphs encode PAD directly.
pub fn recollect(bank: KarmaBank, context: Glyph) -> Option(Recollection) {
  let nothing = Trace(pad.neutral(), 0.0)
  let #(all, pain, other) =
    list.fold(bank.memories, #(nothing, nothing, nothing), fn(acc, m) {
      let match = viva_glyph.similarity(m.context_glyph, context)
      case match >=. min_context_match {
        False -> acc
        True -> {
          let #(all, pain, other) = acc
          let weight = match *. strength(m, bank.clock)
          let felt = Trace(pad_glyph.decode(m.glyph), weight)
          case m.painful {
            True -> #(join(all, felt), join(pain, felt), other)
            False -> #(join(all, felt), pain, join(other, felt))
          }
        }
      }
    })
  case all.weight >. 0.0 {
    True ->
      Some(Recollection(
        all.feeling,
        evidence(all.weight),
        pain: pain,
        other: other,
      ))
    False -> None
  }
}

/// Weighted mean of two traces, which stays inside the PAD cube.
fn join(a: Trace, b: Trace) -> Trace {
  let total = a.weight +. b.weight
  case total >. 0.0 {
    True -> Trace(pad.lerp(a.feeling, b.feeling, b.weight /. total), total)
    False -> a
  }
}

fn evidence(weight: Float) -> Float {
  weight /. { weight +. 1.0 }
}

/// Feeling and confidence once the pain is held back by `trust` (0-1). What
/// was lived there without pain keeps its full weight, so a place that
/// became good can feel good.
pub fn hold_back_pain(r: Recollection, trust: Float) -> #(Pad, Float) {
  let held = Trace(..r.pain, weight: r.pain.weight *. { 1.0 -. trust })
  let left = join(r.other, held)
  let before = evidence(r.pain.weight +. r.other.weight)
  case trust >. 0.0 && before >. 0.0 {
    True -> #(left.feeling, r.confidence *. evidence(left.weight) /. before)
    False -> #(r.feeling, r.confidence)
  }
}

/// Let an evoked feeling fade for `dt` simulated seconds.
pub fn fade(
  recollection: Option(Recollection),
  dt: Float,
) -> Option(Recollection) {
  case recollection {
    None -> None
    Some(r) -> {
      let confidence = r.confidence *. float.exponential(0.0 -. dt /. fade_time)
      case confidence >. 0.001 {
        True -> Some(Recollection(..r, confidence: confidence))
        False -> None
      }
    }
  }
}

/// Calculate karmic weight of an action
fn calculate_karma(intensity: Float) -> Float {
  // Karma = intensity^2 (more intense actions have more weight)
  float.min(intensity *. intensity, 1.0)
}

/// Search similar memories
pub fn recall(
  bank: KarmaBank,
  query: GlyphQuery,
  limit: Int,
) -> List(GlyphMemory) {
  bank.memories
  |> list.map(fn(m) {
    let emotion_sim = viva_glyph.similarity(m.glyph, query.glyph)
    let context_sim =
      viva_glyph.similarity(m.context_glyph, query.context_glyph)
    let combined = 0.6 *. emotion_sim +. 0.4 *. context_sim
    #(m, combined)
  })
  |> list.sort(fn(a, b) { float.compare(b.1, a.1) })
  |> list.take(limit)
  |> list.map(fn(pair) { pair.0 })
}

/// Search memories and increment access_count
pub fn recall_and_strengthen(
  bank: KarmaBank,
  query: GlyphQuery,
  limit: Int,
) -> #(KarmaBank, List(GlyphMemory)) {
  let recalled = recall(bank, query, limit)
  let recalled_ids = list.map(recalled, fn(m) { m.id })

  // Increment access_count of accessed memories
  let memories =
    bank.memories
    |> list.map(fn(m) {
      case list.contains(recalled_ids, m.id) {
        True -> GlyphMemory(..m, access_count: m.access_count + 1)
        False -> m
      }
    })

  #(KarmaBank(..bank, memories: memories), recalled)
}

/// Memories made in this life. Inherited ones already reached the collective
/// when they were first lived.
pub fn own(bank: KarmaBank) -> List(GlyphMemory) {
  list.filter(bank.memories, fn(m) { m.life_number == bank.life_number })
}

/// Select transcendent memories of this life (high DRE)
pub fn select_transcendent(
  bank: KarmaBank,
  threshold: Float,
) -> List(GlyphMemory) {
  own(bank)
  |> list.filter(fn(m) { m.karma_weight >. threshold })
  |> list.sort(fn(a, b) { float.compare(b.karma_weight, a.karma_weight) })
}

/// Update clear light proximity
pub fn update_clear_light(bank: KarmaBank, current_g: Glyph) -> KarmaBank {
  let clear_light = glyph.new(pad_glyph.neutral_tokens)
  // similarity goes from 0 to 1, where 1 = identical
  let proximity = viva_glyph.similarity(current_g, clear_light)

  KarmaBank(..bank, clear_light_proximity: proximity)
}

/// Advance one tick without simulated time
pub fn tick(bank: KarmaBank) -> KarmaBank {
  advance(bank, 0.0)
}

/// Advance one tick lasting `dt` simulated seconds
pub fn advance(bank: KarmaBank, dt: Float) -> KarmaBank {
  KarmaBank(..bank, tick: bank.tick + 1, clock: bank.clock +. dt)
}

// =============================================================================
// DRE SCORING (Distinctiveness × Recency × Emotionality)
// =============================================================================

/// Calculate complete DRE score
pub fn dre_score(memory: GlyphMemory, current_tick: Int) -> Float {
  let distinctiveness = calc_distinctiveness(memory)
  let recency = calc_recency(memory, current_tick)
  let emotionality = memory.karma_weight

  distinctiveness *. recency *. emotionality
}

/// Distinctiveness: how unique the glyph is
fn calc_distinctiveness(memory: GlyphMemory) -> Float {
  // Use first token as uniqueness proxy
  let tokens = memory.glyph.tokens
  case tokens {
    [t1, ..] -> {
      // Extreme tokens (near 0 or 255) are more distinct
      let dist_from_center =
        int.absolute_value(t1 - 128)
        |> int.to_float()
      dist_from_center /. 128.0
    }
    _ -> 0.5
  }
}

/// Recency: recent memories have more weight
fn calc_recency(memory: GlyphMemory, current_tick: Int) -> Float {
  let age = int.to_float(current_tick - memory.created_at)
  // Exponential decay - 0.99^age (half-life ~69 ticks)
  case float.power(0.99, age) {
    Ok(value) -> value
    Error(_) -> 1.0
  }
}

// =============================================================================
// STATISTICS
// =============================================================================

/// Bank statistics
pub fn stats(bank: KarmaBank) -> String {
  let n_memories = list.length(bank.memories)
  let n_transcendent =
    bank.memories
    |> list.filter(fn(m) { m.karma_weight >. 0.7 })
    |> list.length()

  "KarmaBank: "
  <> int.to_string(n_memories)
  <> " memories, "
  <> int.to_string(n_transcendent)
  <> " transcendent, karma="
  <> float_to_string(bank.total_karma)
  <> ", light="
  <> float_to_string(bank.clear_light_proximity)
}

fn float_to_string(f: Float) -> String {
  let rounded =
    float.round(f *. 100.0) |> int.to_float() |> fn(x) { x /. 100.0 }
  float.to_string(rounded)
}
