//// Soul - The heart of VIVA
////
//// Actor that maintains emotional state (PAD) and evolves via O-U dynamics.
//// Now integrated with Glyph, KarmaBank, and full lifecycle.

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
    light: Int,
    // 0-1023
    sound: Int,
    // 0-1023
    touch: Bool,
    entity: Option(String),
  )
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

  /// Get inner voice (verbalized self-reflection)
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

/// Get inner voice (verbalized self-reflection)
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
// INTERNAL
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

  // Initialize self-model from initial state
  let self_model = reflexivity.from_initial(initial_pad, initial_glyph)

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
    self_model: self_model,
    narrative: narrative.new(),
    imprint: imprint_state,
    last_sensation: SensationInput(
      light: 500,
      sound: 200,
      touch: False,
      entity: None,
    ),
    inner_life: inner_life.from_initial(initial_pad, initial_glyph),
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
  case state.recollection {
    Some(r) if state.memory_influence >. 0.0 -> {
      let pull = fn(evoked: #(Pad, Float)) {
        pad.lerp(
          target,
          evoked.0,
          float.min(state.memory_influence, 1.0) *. evoked.1,
        )
      }
      let feared = pull(#(r.feeling, r.confidence))
      case state.healing {
        False -> feared
        True -> {
          let healed =
            pull(memory.hold_back_pain(r, safety.trust(state.safety)))
          // A blow taken in a good mood can be a pleasant memory: healing
          // must never leave her worse than remembering would.
          case healed.pleasure >. feared.pleasure {
            True -> healed
            False -> feared
          }
        }
      }
    }
    _ -> target
  }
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
pub fn advance(state: SoulState, input: Input) -> SoulState {
  case input {
    // === Commands ===
    Stimulate(stimulus, intensity) -> {
      // Apply stimulus
      let emotional = viva_emotion.feel(state.emotional, stimulus, intensity)

      // Update glyph
      let new_glyph = pad_glyph.encode(viva_emotion.get_pad(emotional))

      let hurts = is_painful(state, stimulus)

      // Evoke the past before storing, so nothing recalls itself.
      let recollection = case intensity >. 0.3 {
        True -> memory.recollect(state.karma_bank, state.context_glyph)
        False -> state.recollection
      }

      // Store experience if intensity is significant
      let karma_bank = case intensity >. 0.3 {
        True -> {
          let trajectory = compute_trajectory(state.current_glyph, new_glyph)
          memory.remember(
            state.karma_bank,
            new_glyph,
            state.context_glyph,
            trajectory,
            intensity,
            painful: hurts,
          )
        }
        False -> state.karma_bank
      }

      // Narrative: record causal link if glyph changed significantly
      let new_narrative = case
        intensity >. 0.3 && !glyph.equals(state.current_glyph, new_glyph)
      {
        True -> {
          // Record: previous state CAUSED new state (via stimulus)
          narrative.record_caused(
            state.narrative,
            state.current_glyph,
            new_glyph,
            state.tick_count,
          )
        }
        False -> state.narrative
      }

      SoulState(
        ..state,
        emotional: emotional,
        current_glyph: new_glyph,
        karma_bank: karma_bank,
        recollection: recollection,
        // Too weak to be remembered still means the place is not calm.
        safety: case intensity >. 0.0 && hurts {
          True -> safety.hurt(state.safety)
          False -> state.safety
        },
        narrative: new_narrative,
      )
    }

    Step(dt) if dt <=. 0.0 -> state
    Step(dt) -> {
      let new_body = embodiment.live(state.body, dt)
      // Shift the O-U target for this step only. Persistent needs are not
      // repeated stimuli, and must not rewrite the personality baseline.
      let offset = embodiment.to_pad_delta(new_body)
      let config = state.emotional.config
      let target =
        pad.add(
          config.baseline,
          pad.scale(pad.new(offset.x, offset.y, offset.z), state.body_influence),
        )
        |> remember_into(state)
      let embodied =
        viva_emotion.EmotionalState(
          ..state.emotional,
          config: dynamics.DynamicsConfig(..config, baseline: target),
        )
      let #(next, noise_seed) =
        evolve_emotional(embodied, state.noise_sigma, state.noise_seed, dt)
      let emotional = viva_emotion.EmotionalState(..next, config: config)

      // Update glyph
      let new_glyph = pad_glyph.encode(viva_emotion.get_pad(emotional))

      // Update clear light proximity
      let karma_bank = memory.update_clear_light(state.karma_bank, new_glyph)

      // Karma bank tick
      let karma_bank = memory.advance(karma_bank, dt)

      // Get current PAD for cognitive processing
      let current_pad = viva_emotion.get_pad(emotional)

      // Process all cognitive subsystems in one call
      let cognitive_state =
        cognition.from_components(
          state.self_model,
          state.narrative,
          state.imprint,
          state.inner_life,
        )

      let sensation =
        cognition.SensoryInput(
          light: state.last_sensation.light,
          sound: state.last_sensation.sound,
          touch: state.last_sensation.touch,
          entity: state.last_sensation.entity,
        )

      let cog_result =
        cognition.tick(
          cognitive_state,
          current_pad,
          new_glyph,
          state.current_glyph,
          sensation,
          new_body.energy,
          state.tick_count + 1,
        )

      // Build new state with cognitive results
      let new_state =
        SoulState(
          ..state,
          emotional: emotional,
          current_glyph: new_glyph,
          karma_bank: karma_bank,
          body: new_body,
          self_model: cog_result.self_model,
          narrative: cog_result.narrative,
          imprint: cog_result.imprint,
          inner_life: cog_result.inner_life,
          tick_count: state.tick_count + 1,
          age: state.age +. dt,
          recollection: memory.fade(state.recollection, dt),
          safety: safety.stay(state.safety, dt),
          noise_seed: noise_seed,
        )
      new_state
    }

    Delta(pleasure, arousal, dominance) -> {
      // Apply interoception delta to PAD
      let current_pad = viva_emotion.get_pad(state.emotional)
      let new_pad =
        pad.new(
          current_pad.pleasure +. pleasure,
          current_pad.arousal +. arousal,
          current_pad.dominance +. dominance,
        )

      // Recreate emotional state with new PAD (spread update)
      let emotional =
        viva_emotion.EmotionalState(..state.emotional, pad: new_pad)
      let new_glyph = pad_glyph.encode(new_pad)

      SoulState(..state, emotional: emotional, current_glyph: new_glyph)
    }

    Enter(context) ->
      SoulState(
        ..state,
        context_glyph: context,
        recollection: memory.recollect(state.karma_bank, context),
        safety: safety.enter(state.safety, context),
      )
  }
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

fn handle_message(
  state: SoulState,
  message: Message,
) -> actor.Next(SoulState, Message) {
  case message {
    Feel(stimulus, intensity) ->
      actor.continue(advance(state, Stimulate(stimulus, intensity)))
    Tick(dt) -> actor.continue(advance(state, Step(dt)))
    ApplyDelta(p, a, d) -> actor.continue(advance(state, Delta(p, a, d)))
    Resonate(event) -> actor.continue(resonate(state, event))
    Stop -> actor.stop()
    SetContext(context) -> actor.continue(advance(state, Enter(context)))

    Die -> actor.continue(death_state(state))

    Rebirth(config) -> {
      // Reinitialize with new config
      let new_state = init(state.id, config)
      actor.continue(new_state)
    }

    ApplyBodyStimulus(stimulus) -> {
      // Apply stimulus to body (feed, rest, energize, etc)
      let new_body = embodiment.apply_stimulus(state.body, stimulus)
      actor.continue(SoulState(..state, body: new_body))
    }

    ReceiveSensation(light, sound, touch, entity) -> {
      // Store sensory input for imprinting (processed on next Tick)
      let sensation =
        SensationInput(
          light: clamp_int(light, 0, 1023),
          sound: clamp_int(sound, 0, 1023),
          touch: touch,
          entity: entity,
        )
      actor.continue(SoulState(..state, last_sensation: sensation))
    }

    // === Queries ===
    GetPad(reply) -> {
      process.send(reply, viva_emotion.get_pad(state.emotional))
      actor.continue(state)
    }

    GetState(reply) -> {
      process.send(reply, state)
      actor.continue(state)
    }

    GetSnapshot(reply) -> {
      process.send(reply, snapshot(state))
      actor.continue(state)
    }

    Observe(checkpoint, reply) -> {
      let saved = case checkpoint {
        True -> Some(state)
        False -> None
      }
      process.send(
        reply,
        Observation(
          snapshot(state),
          embodiment.is_suffering(state.body),
          state.age >. state.lifespan,
          saved,
        ),
      )
      actor.continue(state)
    }

    IsAlive(reply) -> {
      process.send(reply, state.alive)
      actor.continue(state)
    }

    GetEmotion(reply) -> {
      let classified = viva_emotion.classify(state.emotional)
      let emotion_name = emotion.to_string(classified.emotion)
      process.send(reply, emotion_name)
      actor.continue(state)
    }

    GetGlyph(reply) -> {
      process.send(reply, state.current_glyph)
      actor.continue(state)
    }

    GetKarmaBank(reply) -> {
      process.send(reply, state.karma_bank)
      actor.continue(state)
    }

    GetBody(reply) -> {
      process.send(reply, state.body)
      actor.continue(state)
    }

    GetSelfModel(reply) -> {
      process.send(reply, state.self_model)
      actor.continue(state)
    }

    Introspect(reply) -> {
      let current_pad = viva_emotion.get_pad(state.emotional)
      let result =
        reflexivity.introspect(
          state.self_model,
          current_pad,
          state.current_glyph,
          state.tick_count,
        )
      process.send(reply, result)
      actor.continue(state)
    }

    WhoAmI(reply) -> {
      let description = reflexivity.who_am_i(state.self_model)
      process.send(reply, description)
      actor.continue(state)
    }

    Recall(limit, reply) -> {
      let query =
        memory.GlyphQuery(
          glyph: state.current_glyph,
          context_glyph: state.context_glyph,
        )
      let memories = memory.recall(state.karma_bank, query, limit)
      process.send(reply, memories)
      actor.continue(state)
    }

    GetInnerVoice(reply) -> {
      // Reflect and get verbalized narration
      let current_pad = viva_emotion.get_pad(state.emotional)
      let reflection =
        inner_life.reflect_with_voice(
          state.inner_life,
          current_pad,
          state.current_glyph,
        )
      process.send(reply, reflection.narration)
      actor.continue(
        SoulState(
          ..state,
          inner_life: reflection.inner_life,
          self_model: reflection.inner_life.self_model,
        ),
      )
    }

    Speak(reply) -> {
      // Generate text about current state
      let text = inner_life.speak(state.inner_life)
      process.send(reply, text)
      actor.continue(state)
    }

    GetMonologue(reply) -> {
      // Get recent thoughts
      let thoughts = inner_life.get_monologue(state.inner_life)
      process.send(reply, thoughts)
      actor.continue(state)
    }
  }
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
      let d1 = clamp_int(128 + { t1 - f1 }, 0, 255)
      let d2 = clamp_int(128 + { t2 - f2 }, 0, 255)
      let d3 = clamp_int(128 + { t3 - f3 }, 0, 255)
      let d4 = clamp_int(128 + { t4 - f4 }, 0, 255)
      Some(glyph.new([d1, d2, d3, d4]))
    }
    _, _ -> None
  }
}

fn clamp_int(value: Int, min: Int, max: Int) -> Int {
  case value {
    v if v < min -> min
    v if v > max -> max
    v -> v
  }
}
