//// Soul - The heart of VIVA
////
//// Actor that maintains emotional state (PAD) and evolves via O-U dynamics.

import gleam/erlang/process.{type Subject}
import gleam/float
import gleam/int
import gleam/option.{type Option, None, Some}
import gleam/otp/actor
import viva/embodied/embodiment.{type Body, type BodyStimulus}
import viva/memory/imprint.{type ImprintState}
import viva/memory/memory.{type GlyphMemory, type KarmaBank, type Recollection}
import viva/memory/narrative.{type NarrativeMemory}
import viva/memory/safety.{type Safety}
import viva/soul/cognition
import viva/soul/inner_life.{type InnerLife}
import viva/soul/pad_glyph
import viva/soul/reflexivity.{type SelfModel}
import viva/soul/resonance
import viva/types.{type VivaConfig, type VivaId, type VivaSnapshot}
import viva_emotion
import viva_emotion/dynamics
import viva_emotion/emotion
import viva_emotion/pad.{type Pad}
import viva_emotion/stimulus.{type Stimulus}
import viva_glyph/glyph.{type Glyph}
import viva_math/random.{type Seed}

// =============================================================================
// TYPES
// =============================================================================

/// Soul internal state
pub type SoulState {
  SoulState(
    /// Unique ID of this VIVA
    id: VivaId,
    /// Emotional state (PAD + config + tick)
    emotional: viva_emotion.EmotionalState,
    /// Current Glyph (compact state representation)
    current_glyph: Glyph,
    /// Karma bank (memories)
    karma_bank: KarmaBank,
    /// Physical body (needs, wellbeing)
    body: Body,
    /// Processed tick counter
    tick_count: Int,
    /// Simulated seconds lived in this life
    age: Float,
    /// Natural lifespan in simulated seconds
    lifespan: Float,
    /// Whether alive
    alive: Bool,
    /// Name/identity
    name: String,
    /// Life number (reincarnation)
    life_number: Int,
    /// Current context (for memory)
    context_glyph: Glyph,
    /// Past feeling evoked by the context, fading over time
    recollection: Option(Recollection),
    /// Largest pull of a recollection on the setpoint; zero disables it
    memory_influence: Float,
    /// How much of the body offset reaches the setpoint
    body_influence: Float,
    /// Learned safety of each place
    safety: Safety,
    /// Whether learned safety holds back bad memories
    healing: Bool,
    /// Memories that pass to the next life
    legacy: Int,
    /// Self-model (reflexivity)
    self_model: SelfModel,
    /// Narrative memory (causal links)
    narrative: NarrativeMemory,
    /// Imprinting state (critical period learning)
    imprint: ImprintState,
    /// Last sensory input (for imprinting)
    last_sensation: SensationInput,
    /// Inner life (verbalized self-reflection)
    inner_life: InnerLife,
    /// Diffusion amplitude; zero preserves the original deterministic path.
    noise_sigma: Float,
    /// Immutable PRNG stream, advanced only when noise is enabled.
    noise_seed: Seed,
  )
}

/// Sensory input for imprinting
pub type SensationInput {
  SensationInput(
    // 0-1023
    light: Int,
    // 0-1023
    sound: Int,
    touch: Bool,
    entity: Option(String),
  )
}

/// Convert the soul's stored sensation for cognitive processing.
pub fn to_sensory_input(sensation: SensationInput) -> cognition.SensoryInput {
  let SensationInput(light, sound, touch, entity) = sensation
  cognition.SensoryInput(light:, sound:, touch:, entity:)
}

/// Messages the Soul can receive
pub type Message {

  // === Commands (fire-and-forget) ===
  /// Feel a stimulus with intensity
  Feel(stimulus: Stimulus, intensity: Float)

  /// Emotional evolution tick (dt in seconds)
  Tick(dt: Float)

  /// Apply interoception delta
  ApplyDelta(pleasure: Float, arousal: Float, dominance: Float)

  /// Read and update PAD in one mailbox turn, in the coordinator's event order.
  Resonate(resonance.ResonanceEvent)

  /// Update context
  SetContext(context: Glyph)

  /// Die (initiates death process)
  Die

  /// Stop the OTP process (distinct from the simulated death lifecycle).
  Stop

  /// Rebirth with new config
  Rebirth(config: VivaConfig)

  /// Apply stimulus to body (feed, rest, energize)
  ApplyBodyStimulus(stimulus: BodyStimulus)

  /// Receive sensory input (for imprinting)
  ReceiveSensation(light: Int, sound: Int, touch: Bool, entity: Option(String))

  // === Queries (request-reply) ===
  /// Get current PAD
  GetPad(reply: Subject(Pad))

  /// Get complete state
  GetState(reply: Subject(SoulState))

  /// Get snapshot (for resonance)
  GetSnapshot(reply: Subject(VivaSnapshot))

  /// Post-resonance barrier; only copy the complete state on checkpoint ticks.
  Observe(checkpoint: Bool, reply: Subject(Observation))

  /// Check if alive
  IsAlive(reply: Subject(Bool))

  /// Get emotional classification
  GetEmotion(reply: Subject(String))

  /// Get current glyph
  GetGlyph(reply: Subject(Glyph))

  /// Get karma bank (for bardo)
  GetKarmaBank(reply: Subject(KarmaBank))

  /// Get body state
  GetBody(reply: Subject(Body))

  /// Get self-model
  GetSelfModel(reply: Subject(SelfModel))

  /// Introspect (observe self vs self-model)
  Introspect(reply: Subject(reflexivity.Introspection))

  /// Who am I?
  WhoAmI(reply: Subject(reflexivity.SelfDescription))

  /// Get memories similar to current state
  Recall(limit: Int, reply: Subject(List(GlyphMemory)))

  /// Get inner voice (verbalized self-reflection). Not a pure query: the
  /// reflection also updates the inner life and the self-model.
  GetInnerVoice(reply: Subject(String))

  /// Speak: generate text about current state
  Speak(reply: Subject(String))

  /// Get inner monologue (recent thoughts)
  GetMonologue(reply: Subject(List(String)))
}

/// Compact data for natural death checks, telemetry and periodic recovery.
pub type Observation {
  Observation(
    snapshot: VivaSnapshot,
    suffering: Bool,
    /// Outlived its natural lifespan
    expired: Bool,
    checkpoint: Option(SoulState),
  )
}

// =============================================================================
// ACTOR API
// =============================================================================

/// Start Soul with default configuration
pub fn start(id: VivaId) -> Result(Subject(Message), actor.StartError) {
  start_with_config(id, types.default_config("VIVA-" <> int.to_string(id)))
}

/// Start Soul with custom config
pub fn start_with_config(
  id: VivaId,
  config: VivaConfig,
) -> Result(Subject(Message), actor.StartError) {
  start_from_state(init(id, config))
}

/// Resume a complete state, including its reproducible random stream.
pub fn start_from_state(
  state: SoulState,
) -> Result(Subject(Message), actor.StartError) {
  case start_child(state) {
    Ok(started) -> Ok(started.data)
    Error(e) -> Error(e)
  }
}

/// Factory template retaining the linked worker pid as well as its subject.
@internal
pub fn start_child(state: SoulState) -> actor.StartResult(Subject(Message)) {
  actor.new(state) |> actor.on_message(handle_message) |> actor.start
}

/// Send stimulus to Soul
pub fn feel(
  soul: Subject(Message),
  stimulus: Stimulus,
  intensity: Float,
) -> Nil {
  process.send(soul, Feel(stimulus, intensity))
}

/// Send evolution tick
pub fn tick(soul: Subject(Message), dt: Float) -> Nil {
  process.send(soul, Tick(dt))
}

/// Apply interoception delta
pub fn apply_delta(
  soul: Subject(Message),
  pleasure: Float,
  arousal: Float,
  dominance: Float,
) -> Nil {
  process.send(soul, ApplyDelta(pleasure, arousal, dominance))
}

/// Set current context
pub fn set_context(soul: Subject(Message), context: Glyph) -> Nil {
  process.send(soul, SetContext(context))
}

/// Get current PAD (synchronous, 1s timeout)
pub fn get_pad(soul: Subject(Message)) -> Pad {
  process.call(soul, 1000, fn(reply) { GetPad(reply) })
}

/// Get complete state (synchronous)
pub fn get_state(soul: Subject(Message)) -> SoulState {
  process.call(soul, 1000, fn(reply) { GetState(reply) })
}

/// Get snapshot for resonance
pub fn get_snapshot(soul: Subject(Message)) -> VivaSnapshot {
  process.call(soul, 1000, fn(reply) { GetSnapshot(reply) })
}

/// Check if alive
pub fn is_alive(soul: Subject(Message)) -> Bool {
  process.call(soul, 1000, fn(reply) { IsAlive(reply) })
}

/// Get classified emotion
pub fn get_emotion(soul: Subject(Message)) -> String {
  process.call(soul, 1000, fn(reply) { GetEmotion(reply) })
}

/// Get current glyph
pub fn get_glyph(soul: Subject(Message)) -> Glyph {
  process.call(soul, 1000, fn(reply) { GetGlyph(reply) })
}

/// Get karma bank
pub fn get_karma_bank(soul: Subject(Message)) -> KarmaBank {
  process.call(soul, 1000, fn(reply) { GetKarmaBank(reply) })
}

/// Search similar memories
pub fn recall(soul: Subject(Message), limit: Int) -> List(GlyphMemory) {
  process.call(soul, 1000, fn(reply) { Recall(limit, reply) })
}

/// Kill the Soul
pub fn kill(soul: Subject(Message)) -> Nil {
  process.send(soul, Die)
}

/// Rebirth Soul with new config
pub fn rebirth(soul: Subject(Message), config: VivaConfig) -> Nil {
  process.send(soul, Rebirth(config))
}

/// Apply body stimulus (feed, rest, energize)
pub fn body_stimulus(soul: Subject(Message), stimulus: BodyStimulus) -> Nil {
  process.send(soul, ApplyBodyStimulus(stimulus))
}

/// Receive sensory input (for imprinting)
/// light/sound: 0-1023, entity: Some("Gabriel") if present
pub fn receive_sensation(
  soul: Subject(Message),
  light: Int,
  sound: Int,
  touch: Bool,
  entity: Option(String),
) -> Nil {
  process.send(soul, ReceiveSensation(light, sound, touch, entity))
}

/// Feed the body
pub fn feed(soul: Subject(Message), amount: Float) -> Nil {
  process.send(soul, ApplyBodyStimulus(embodiment.Feed(amount)))
}

/// Rest the body
pub fn rest(soul: Subject(Message), amount: Float) -> Nil {
  process.send(soul, ApplyBodyStimulus(embodiment.Rest(amount)))
}

/// Energize the body
pub fn energize(soul: Subject(Message), amount: Float) -> Nil {
  process.send(soul, ApplyBodyStimulus(embodiment.Energize(amount)))
}

/// Get body state
pub fn get_body(soul: Subject(Message)) -> Body {
  process.call(soul, 1000, fn(reply) { GetBody(reply) })
}

/// Get body wellbeing (0.0-1.0)
pub fn get_wellbeing(soul: Subject(Message)) -> Float {
  let body = process.call(soul, 1000, fn(reply) { GetBody(reply) })
  embodiment.wellbeing(body)
}

/// Is body suffering?
pub fn is_suffering(soul: Subject(Message)) -> Bool {
  let body = process.call(soul, 1000, fn(reply) { GetBody(reply) })
  embodiment.is_suffering(body)
}

/// Get self-model
pub fn get_self_model(soul: Subject(Message)) -> SelfModel {
  process.call(soul, 1000, fn(reply) { GetSelfModel(reply) })
}

/// Introspect: observe self vs self-model
pub fn introspect(soul: Subject(Message)) -> reflexivity.Introspection {
  process.call(soul, 1000, fn(reply) { Introspect(reply) })
}

/// Who am I? Get self-description
pub fn who_am_i(soul: Subject(Message)) -> reflexivity.SelfDescription {
  process.call(soul, 1000, fn(reply) { WhoAmI(reply) })
}

/// Get identity strength (0.0 = undefined, 1.0 = strong sense of self)
pub fn identity_strength(soul: Subject(Message)) -> Float {
  let self_model = process.call(soul, 1000, fn(reply) { GetSelfModel(reply) })
  reflexivity.identity_strength(self_model)
}

/// Am I changing?
pub fn am_i_changing(soul: Subject(Message)) -> Bool {
  let self_model = process.call(soul, 1000, fn(reply) { GetSelfModel(reply) })
  let state = process.call(soul, 1000, fn(reply) { GetState(reply) })
  reflexivity.am_i_changing(self_model, state.tick_count)
}

/// Is imprinting in critical period?
pub fn is_imprinting(soul: Subject(Message)) -> Bool {
  let state = process.call(soul, 1000, fn(reply) { GetState(reply) })
  imprint.is_critical_period(state.imprint, state.tick_count)
}

/// Get imprinting progress (0.0 to 1.0)
pub fn imprinting_progress(soul: Subject(Message)) -> Float {
  let state = process.call(soul, 1000, fn(reply) { GetState(reply) })
  imprint.progress(state.imprint, state.tick_count)
}

/// Get imprinting description
pub fn describe_imprinting(soul: Subject(Message)) -> String {
  let state = process.call(soul, 1000, fn(reply) { GetState(reply) })
  imprint.describe(state.imprint, state.tick_count)
}

/// Get inner voice (verbalized self-reflection). Each call is one more
/// observation of the self, so asking changes the soul.
pub fn get_inner_voice(soul: Subject(Message)) -> String {
  process.call(soul, 1000, fn(reply) { GetInnerVoice(reply) })
}

/// Speak: generate text about current state
pub fn speak(soul: Subject(Message)) -> String {
  process.call(soul, 1000, fn(reply) { Speak(reply) })
}

/// Get inner monologue (recent thoughts)
pub fn get_monologue(soul: Subject(Message)) -> List(String) {
  process.call(soul, 1000, fn(reply) { GetMonologue(reply) })
}

// =============================================================================
// PURE TRANSITIONS
// =============================================================================

/// Configure the next life of a soul: the same nature, and the strongest part
/// of its past. What it learned about each place goes along, or the fear would
/// be inherited without the healing.
pub fn heir(state: SoulState, config: VivaConfig) -> VivaConfig {
  types.VivaConfig(
    ..config,
    lifespan: state.lifespan,
    memory_influence: state.memory_influence,
    body_influence: state.body_influence,
    healing: state.healing,
    legacy: state.legacy,
    past: case state.legacy > 0 {
      True ->
        types.Past(
          memories: memory.legacy(state.karma_bank, state.legacy),
          places: state.safety.places,
        )
      False -> types.no_past
    },
  )
}

/// Initialize the same state for actor and sequential execution.
pub fn init(id: VivaId, config: VivaConfig) -> SoulState {
  // Initial mood sets pleasure, not the long-term personality target.
  let initial_pad = pad.new(config.initial_mood *. 2.0 -. 1.0, 0.0, 0.0)
  let emotional =
    viva_emotion.EmotionalState(..viva_emotion.new(), pad: initial_pad)

  // Initial glyph neutral or from first inherited
  let initial_glyph = case config.inherited_glyphs {
    [first, ..] -> first
    [] -> pad_glyph.encode(emotional.pad)
  }

  // Initial KarmaBank
  let karma_bank = case config.life_number {
    1 -> memory.new(1)
    n -> memory.from_transcendent(n, config.past.memories, config.initial_mood)
  }

  let karma_bank =
    memory.KarmaBank(..karma_bank, total_karma: config.initial_karma)

  let inner_life = inner_life.from_initial(initial_pad, initial_glyph)

  // Initialize imprinting (start critical period immediately)
  let imprint_state =
    imprint.new_default()
    |> imprint.start(0)

  SoulState(
    id: id,
    emotional: emotional,
    current_glyph: initial_glyph,
    karma_bank: karma_bank,
    body: embodiment.new(),
    tick_count: 0,
    age: 0.0,
    lifespan: config.lifespan,
    alive: True,
    name: config.name,
    life_number: config.life_number,
    context_glyph: glyph.neutral(),
    recollection: None,
    memory_influence: config.memory_influence,
    body_influence: config.body_influence,
    safety: safety.enter(safety.Safety(config.past.places), glyph.neutral()),
    healing: config.healing,
    legacy: config.legacy,
    self_model: inner_life.self_model,
    narrative: narrative.new(),
    imprint: imprint_state,
    last_sensation: SensationInput(
      light: 500,
      sound: 200,
      touch: False,
      entity: None,
    ),
    inner_life: inner_life,
    noise_sigma: config.noise_sigma,
    noise_seed: random.from_int(config.seed),
  )
}

/// Inputs shared by the actor and the sequential soul pool.
pub type Input {
  Stimulate(stimulus: Stimulus, intensity: Float)
  Step(dt: Float)
  Delta(pleasure: Float, arousal: Float, dominance: Float)
  /// Enter a context, evoking what happened there before
  Enter(context: Glyph)
}

/// Blend the evoked past into this step's setpoint. A convex blend, so
/// repeated memories cannot push the target beyond what was really felt.
fn remember_into(target: Pad, state: SoulState) -> Pad {
  case evoked(target, state) {
    Some(past) -> pull(target, past, state)
    None -> target
  }
}

fn pull(target: Pad, past: #(Pad, Float), state: SoulState) -> Pad {
  pad.lerp(target, past.0, float.min(state.memory_influence, 1.0) *. past.1)
}

/// The feeling and the confidence that this step takes from the past: with the
/// pain held back, or as it was evoked.
fn evoked(target: Pad, state: SoulState) -> Option(#(Pad, Float)) {
  case state.recollection {
    Some(r) if state.memory_influence >. 0.0 -> {
      let feared = #(r.feeling, r.confidence)
      case state.healing {
        False -> Some(feared)
        True -> {
          let healed = memory.hold_back_pain(r, safety.trust(state.safety))
          // A blow taken in a good mood can be a pleasant memory: healing
          // must never leave her worse than remembering would.
          case
            pull(target, healed, state).pleasure
            >. pull(target, feared, state).pleasure
          {
            True -> Some(healed)
            False -> Some(feared)
          }
        }
      }
    }
    _ -> None
  }
}

/// How bad the past is that a step of `dt` seconds would use now (0-1). When
/// she feels well, a step may use the healed past although it is the worse one
/// of the two, because it is also the weaker one. That is no new fear, so it
/// never counts for more than the past as it was evoked.
@internal
pub fn dread(state: SoulState, dt: Float) -> Float {
  let target = bodily(state, embodiment.live(state.body, dt))
  case evoked(target, state), state.recollection {
    Some(#(feeling, confidence)), Some(r) ->
      float.min(
        badness(feeling) *. confidence,
        badness(r.feeling) *. r.confidence,
      )
    _, _ -> 0.0
  }
}

fn badness(feeling: Pad) -> Float {
  float.max(0.0, 0.0 -. feeling.pleasure)
}

/// Advance emotional dynamics with optional seeded Gaussian diffusion.
/// sigma is the diffusion amplitude, not a multiplier of default volatility.
/// Raw Pad construction deliberately avoids clipping the N(0,1) samples.
pub fn evolve_emotional(
  emotional: viva_emotion.EmotionalState,
  sigma: Float,
  seed: Seed,
  dt: Float,
) -> #(viva_emotion.EmotionalState, Seed) {
  case sigma >. 0.0 {
    False -> {
      let #(next, _) = viva_emotion.tick(emotional, dt)
      #(next, seed)
    }
    True -> {
      let #(p, seed) = random.standard_normal(seed)
      let #(a, seed) = random.standard_normal(seed)
      let #(d, seed) = random.standard_normal(seed)
      let noisy =
        viva_emotion.EmotionalState(
          ..emotional,
          config: dynamics.DynamicsConfig(..emotional.config, volatility: sigma),
        )
      let #(next, _) = viva_emotion.tick_with_noise(noisy, dt, pad.Pad(p, a, d))
      #(viva_emotion.EmotionalState(..next, config: emotional.config), seed)
    }
  }
}

/// Pure transition: actor and pool share the complete body/cognition dynamics.
/// A step that is not above zero, or that no clock could count, changes nothing.
pub fn advance(state: SoulState, input: Input) -> SoulState {
  case input {
    Stimulate(stimulus, intensity) -> undergo(state, stimulus, intensity)
    Step(dt) ->
      case
        dt >. 0.0 && lasts(state.age, dt) && lasts(state.karma_bank.clock, dt)
      {
        True -> live(state, dt)
        False -> state
      }
    Delta(pleasure, arousal, dominance) ->
      shift(state, pleasure, arousal, dominance)
    Enter(context) -> enter(state, context)
  }
}

/// Whether a clock is still finite `dt` seconds later. Never true for a `dt`
/// that is not finite, which only JavaScript can send.
fn lasts(clock: Float, dt: Float) -> Bool {
  dt <=. max_clock -. clock
}

/// The largest double.
const max_clock = 1.7976931348623157e308

/// An emotional state and the glyph that encodes it, which change together.
type Mood {
  Mood(emotional: viva_emotion.EmotionalState, glyph: Glyph)
}

fn express(emotional: viva_emotion.EmotionalState) -> Mood {
  Mood(emotional, pad_glyph.encode(viva_emotion.get_pad(emotional)))
}

// --- Stimulate ---------------------------------------------------------------

/// What one stimulus was to this soul, before any of it is recorded.
type Experience {
  Experience(
    /// Mood right after the stimulus
    mood: Mood,
    intensity: Float,
    /// Whether the stimulus is a blow
    painful: Bool,
    /// Whether it is strong enough to be remembered and to evoke the past
    memorable: Bool,
  )
}

fn undergo(state: SoulState, felt: Stimulus, intensity: Float) -> SoulState {
  let experience =
    Experience(
      mood: express(viva_emotion.feel(state.emotional, felt, intensity)),
      intensity: intensity,
      painful: is_painful(state, felt),
      memorable: intensity >. 0.3,
    )
  // Every stage reads the state from before the stimulus, so the past is
  // evoked without the new memory and nothing recalls itself.
  let recollection = evoke(state, experience)
  let karma_bank = memorize(state, experience)
  let narrative = narrate(state, experience)
  let safety = learn_safety(state, experience)

  SoulState(
    ..state,
    emotional: experience.mood.emotional,
    current_glyph: experience.mood.glyph,
    karma_bank: karma_bank,
    recollection: recollection,
    safety: safety,
    narrative: narrative,
  )
}

fn evoke(state: SoulState, experience: Experience) -> Option(Recollection) {
  case experience.memorable {
    True -> memory.recollect(state.karma_bank, state.context_glyph)
    False -> state.recollection
  }
}

fn memorize(state: SoulState, experience: Experience) -> KarmaBank {
  case experience.memorable {
    True ->
      memory.remember(
        state.karma_bank,
        experience.mood.glyph,
        state.context_glyph,
        compute_trajectory(state.current_glyph, experience.mood.glyph),
        experience.intensity,
        painful: experience.painful,
      )
    False -> state.karma_bank
  }
}

/// Record that the previous state caused the new one, if the glyph changed.
fn narrate(state: SoulState, experience: Experience) -> NarrativeMemory {
  let new_glyph = experience.mood.glyph
  case experience.memorable && !glyph.equals(state.current_glyph, new_glyph) {
    True ->
      narrative.record_caused(
        state.narrative,
        state.current_glyph,
        new_glyph,
        state.tick_count,
      )
    False -> state.narrative
  }
}

/// Too weak to be remembered still means the place is not calm.
fn learn_safety(state: SoulState, experience: Experience) -> Safety {
  case experience.intensity >. 0.0 && experience.painful {
    True -> safety.hurt(state.safety)
    False -> state.safety
  }
}

// --- Step --------------------------------------------------------------------

/// Where the O-U process took the mood, and the PRNG stream it left behind.
type Drift {
  Drift(mood: Mood, noise_seed: Seed)
}

/// Live `dt` > 0 seconds: body, setpoint, mood, memories, then cognition.
fn live(state: SoulState, dt: Float) -> SoulState {
  let body = embodiment.live(state.body, dt)
  let drift = evolve_mood(state, setpoint(state, body), dt)
  let karma_bank =
    state.karma_bank
    |> memory.update_clear_light(drift.mood.glyph)
    |> memory.advance(dt)
  let tick_count = state.tick_count + 1
  let thought = think(state, drift.mood, body, tick_count)

  SoulState(
    ..state,
    emotional: drift.mood.emotional,
    current_glyph: drift.mood.glyph,
    karma_bank: karma_bank,
    body: body,
    self_model: thought.self_model,
    narrative: thought.narrative,
    imprint: thought.imprint,
    inner_life: thought.inner_life,
    tick_count: tick_count,
    age: state.age +. dt,
    recollection: memory.fade(state.recollection, dt),
    safety: safety.stay(state.safety, dt),
    noise_seed: drift.noise_seed,
  )
}

/// The O-U target for one step: personality, moved by the body as it is now
/// and by the past as it was evoked, before this step fades it.
fn setpoint(state: SoulState, body: Body) -> Pad {
  bodily(state, body) |> remember_into(state)
}

fn bodily(state: SoulState, body: Body) -> Pad {
  let offset = embodiment.to_pad_delta(body)
  pad.add(
    state.emotional.config.baseline,
    pad.scale(pad.new(offset.x, offset.y, offset.z), state.body_influence),
  )
}

/// Evolve the mood towards `target` for this step only. Persistent needs are
/// not repeated stimuli, and must not rewrite the personality baseline.
fn evolve_mood(state: SoulState, target: Pad, dt: Float) -> Drift {
  let config = state.emotional.config
  let embodied =
    viva_emotion.EmotionalState(
      ..state.emotional,
      config: dynamics.DynamicsConfig(..config, baseline: target),
    )
  let #(next, noise_seed) =
    evolve_emotional(embodied, state.noise_sigma, state.noise_seed, dt)
  Drift(
    mood: express(viva_emotion.EmotionalState(..next, config: config)),
    noise_seed: noise_seed,
  )
}

/// Process all cognitive subsystems in one call.
fn think(
  state: SoulState,
  mood: Mood,
  body: Body,
  tick_count: Int,
) -> cognition.CognitionResult {
  cognition.new(
    state.self_model,
    state.narrative,
    state.imprint,
    state.inner_life,
  )
  |> cognition.tick(
    viva_emotion.get_pad(mood.emotional),
    mood.glyph,
    state.current_glyph,
    to_sensory_input(state.last_sensation),
    body.energy,
    tick_count,
  )
}

// --- Delta and Enter ---------------------------------------------------------

/// Apply an interoception delta to the PAD, clamped to the cube.
fn shift(
  state: SoulState,
  pleasure: Float,
  arousal: Float,
  dominance: Float,
) -> SoulState {
  let current = viva_emotion.get_pad(state.emotional)
  let shifted =
    pad.new(
      current.pleasure +. pleasure,
      current.arousal +. arousal,
      current.dominance +. dominance,
    )
  let mood =
    express(viva_emotion.EmotionalState(..state.emotional, pad: shifted))
  SoulState(..state, emotional: mood.emotional, current_glyph: mood.glyph)
}

fn enter(state: SoulState, context: Glyph) -> SoulState {
  SoulState(
    ..state,
    context_glyph: context,
    recollection: memory.recollect(state.karma_bank, context),
    safety: safety.enter(state.safety, context),
  )
}

/// Pain is what the stimulus means to this soul, not how it felt after
/// clamping: a blow still counts when pleasure is already at the floor.
fn is_painful(state: SoulState, felt: Stimulus) -> Bool {
  stimulus.to_pad_delta_with(felt, state.emotional.stimulus_weights).pleasure
  <. 0.0
}

/// Feel another soul's emotion, shared by actors and sequential harnesses.
@internal
pub fn resonate(
  state: SoulState,
  event: resonance.ResonanceEvent,
) -> SoulState {
  let old = viva_emotion.get_pad(state.emotional)
  let next = resonance.apply_resonance(old, event, 0.5)
  advance(
    state,
    Delta(
      next.pleasure -. old.pleasure,
      next.arousal -. old.arousal,
      next.dominance -. old.dominance,
    ),
  )
}

/// The same Die command when only a checkpoint remains to enter bardo.
@internal
pub fn death_state(state: SoulState) -> SoulState {
  let emotional = viva_emotion.feel(state.emotional, stimulus.NearDeath, 1.0)
  SoulState(
    ..state,
    emotional: emotional,
    current_glyph: pad_glyph.encode(viva_emotion.get_pad(emotional)),
    alive: False,
  )
}

/// What the coordinator and resonance see of a soul.
@internal
pub fn snapshot(state: SoulState) -> VivaSnapshot {
  types.VivaSnapshot(
    id: state.id,
    pad: viva_emotion.get_pad(state.emotional),
    glyph: state.current_glyph,
    alive: state.alive,
    tick: state.tick_count,
    life_number: state.life_number,
    age: state.age,
  )
}

// =============================================================================
// MAILBOX
// =============================================================================

/// One mailbox turn. A command leaves a new soul, a query sends an answer, and
/// the inner voice does both. What each message means is decided by pure
/// functions: only this one and `answer` touch the actor.
fn handle_message(
  state: SoulState,
  message: Message,
) -> actor.Next(SoulState, Message) {
  case message {
    // === Commands ===
    Feel(stimulus, intensity) ->
      actor.continue(advance(state, Stimulate(stimulus, intensity)))
    Tick(dt) -> actor.continue(advance(state, Step(dt)))
    ApplyDelta(p, a, d) -> actor.continue(advance(state, Delta(p, a, d)))
    Resonate(event) -> actor.continue(resonate(state, event))
    SetContext(context) -> actor.continue(advance(state, Enter(context)))
    Die -> actor.continue(death_state(state))
    Stop -> actor.stop()
    Rebirth(config) -> actor.continue(init(state.id, config))
    ApplyBodyStimulus(stimulus) -> actor.continue(treat(state, stimulus))
    ReceiveSensation(light, sound, touch, entity) ->
      actor.continue(sense(state, light, sound, touch, entity))

    // === Queries ===
    GetPad(reply) -> answer(state, reply, viva_emotion.get_pad(state.emotional))
    GetState(reply) -> answer(state, reply, state)
    GetSnapshot(reply) -> answer(state, reply, snapshot(state))
    Observe(checkpoint, reply) ->
      answer(state, reply, observation(state, checkpoint))
    IsAlive(reply) -> answer(state, reply, state.alive)
    GetEmotion(reply) -> answer(state, reply, emotion_name(state))
    GetGlyph(reply) -> answer(state, reply, state.current_glyph)
    GetKarmaBank(reply) -> answer(state, reply, state.karma_bank)
    GetBody(reply) -> answer(state, reply, state.body)
    GetSelfModel(reply) -> answer(state, reply, state.self_model)
    Introspect(reply) -> answer(state, reply, introspection(state))
    WhoAmI(reply) ->
      answer(state, reply, reflexivity.who_am_i(state.self_model))
    Recall(limit, reply) -> answer(state, reply, similar_memories(state, limit))
    Speak(reply) -> answer(state, reply, inner_life.speak(state.inner_life))
    GetMonologue(reply) ->
      answer(state, reply, inner_life.get_monologue(state.inner_life))

    // === Reflection: a request that also changes the soul ===
    GetInnerVoice(reply) -> {
      let Reflection(narration, next) = reflect(state)
      answer(next, reply, narration)
    }
  }
}

/// Reply first, then go on as `next`.
fn answer(
  next: SoulState,
  reply: Subject(a),
  value: a,
) -> actor.Next(SoulState, Message) {
  process.send(reply, value)
  actor.continue(next)
}

// --- Commands ----------------------------------------------------------------

fn treat(state: SoulState, stimulus: BodyStimulus) -> SoulState {
  SoulState(..state, body: embodiment.apply_stimulus(state.body, stimulus))
}

/// Keep a sensation, within the range of the sensors, for the next tick.
fn sense(
  state: SoulState,
  light: Int,
  sound: Int,
  touch: Bool,
  entity: Option(String),
) -> SoulState {
  SoulState(
    ..state,
    last_sensation: SensationInput(
      light: int.clamp(light, 0, 1023),
      sound: int.clamp(sound, 0, 1023),
      touch: touch,
      entity: entity,
    ),
  )
}

// --- Queries -----------------------------------------------------------------

fn observation(state: SoulState, checkpoint: Bool) -> Observation {
  Observation(
    snapshot: snapshot(state),
    suffering: embodiment.is_suffering(state.body),
    expired: state.age >. state.lifespan,
    checkpoint: case checkpoint {
      True -> Some(state)
      False -> None
    },
  )
}

fn emotion_name(state: SoulState) -> String {
  emotion.to_string(viva_emotion.classify(state.emotional).emotion)
}

fn introspection(state: SoulState) -> reflexivity.Introspection {
  reflexivity.introspect(
    state.self_model,
    viva_emotion.get_pad(state.emotional),
    state.current_glyph,
    state.tick_count,
  )
}

fn similar_memories(state: SoulState, limit: Int) -> List(GlyphMemory) {
  let query =
    memory.GlyphQuery(
      glyph: state.current_glyph,
      context_glyph: state.context_glyph,
    )
  memory.recall(state.karma_bank, query, limit)
}

// --- Reflection --------------------------------------------------------------

/// What the soul told itself, and the soul that heard it.
type Reflection {
  Reflection(narration: String, next: SoulState)
}

/// Listening to the inner voice is an observation of the self: it moves the
/// inner life and the self-model, even when no simulated time passes.
fn reflect(state: SoulState) -> Reflection {
  let reflection =
    inner_life.reflect_with_voice(
      state.inner_life,
      viva_emotion.get_pad(state.emotional),
      state.current_glyph,
    )
  Reflection(
    narration: reflection.narration,
    next: SoulState(
      ..state,
      inner_life: reflection.inner_life,
      self_model: reflection.inner_life.self_model,
    ),
  )
}

// =============================================================================
// HELPERS
// =============================================================================

/// Compute trajectory between two glyphs
fn compute_trajectory(from: Glyph, to: Glyph) -> Option(Glyph) {
  // Trajectory = difference between glyphs
  let from_tokens = from.tokens
  let to_tokens = to.tokens

  case from_tokens, to_tokens {
    [f1, f2, f3, f4], [t1, t2, t3, t4] -> {
      // Delta normalized to [0, 255]
      let d1 = int.clamp(128 + { t1 - f1 }, 0, 255)
      let d2 = int.clamp(128 + { t2 - f2 }, 0, 255)
      let d3 = int.clamp(128 + { t3 - f3 }, 0, 255)
      let d4 = int.clamp(128 + { t4 - f4 }, 0, 255)
      Some(glyph.new([d1, d2, d3, d4]))
    }
    _, _ -> None
  }
}
