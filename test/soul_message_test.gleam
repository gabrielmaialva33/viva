//// The mailbox of a soul, one message family at a time: commands change it in
//// silence, queries answer and change nothing, and the inner voice does both.

import gleam/erlang/process.{type Subject}
import gleam/list
import gleam/option.{None, Some}
import gleam/string
import viva/embodied/embodiment
import viva/memory/memory
import viva/memory/narrative
import viva/soul/inner_life
import viva/soul/reflexivity
import viva/soul/resonance
import viva/soul/soul
import viva/types
import viva_emotion
import viva_emotion/emotion
import viva_emotion/stimulus
import viva_glyph/glyph

/// A soul with a past in two places, far from its usual self, so that
/// reflecting gives an insight. Its two self-models and its two clocks disagree,
/// which tells apart the readers of each. The next observation is the tenth,
/// the one that moves the baseline, so a second voice says something else.
fn shaken() -> soul.SoulState {
  let place = glyph.new([9, 9, 9, 9])
  let state =
    list.fold(
      [
        soul.Enter(place),
        soul.Step(0.1),
        soul.Stimulate(stimulus.Threat, 0.8),
        soul.Enter(glyph.new([200, 100, 50, 25])),
        soul.Stimulate(stimulus.Success, 0.5),
        soul.Step(0.1),
        soul.Enter(place),
        soul.Delta(-2.0, 2.0, -2.0),
      ],
      soul.init(1, types.default_config("messages")),
      soul.advance,
    )
  let inner_model =
    reflexivity.SelfModel(..state.inner_life.self_model, observations: 9)
  soul.SoulState(
    ..state,
    self_model: reflexivity.new(),
    tick_count: 40,
    inner_life: inner_life.InnerLife(
      ..state.inner_life,
      self_model: inner_model,
      voice_style: narrative.Factual,
    ),
  )
}

fn with_actor(state: soul.SoulState, run: fn(Subject(soul.Message)) -> a) -> a {
  let assert Ok(actor) = soul.start_from_state(state)
  let result = run(actor)
  process.send(actor, soul.Stop)
  result
}

/// Queue every message before the soul can be asked for the outcome.
fn after(
  state: soul.SoulState,
  messages: List(soul.Message),
) -> soul.SoulState {
  use actor <- with_actor(state)
  list.each(messages, process.send(actor, _))
  soul.get_state(actor)
}

/// Everything waiting in a subject, oldest first.
fn drain(subject: Subject(a)) -> List(a) {
  case process.receive(subject, 0) {
    Ok(message) -> [message, ..drain(subject)]
    Error(Nil) -> []
  }
}

// --- Commands ----------------------------------------------------------------

pub fn dynamic_commands_are_the_shared_transitions_test() {
  let state = shaken()
  let event =
    resonance.ResonanceEvent(2, 1, glyph.new([255, 0, 200, 9]), 0.7, 3)
  let place = glyph.new([200, 100, 50, 25])
  assert after(state, [soul.Feel(stimulus.Threat, 0.8)])
    == soul.advance(state, soul.Stimulate(stimulus.Threat, 0.8))
  assert after(state, [soul.ApplyDelta(0.3, -0.2, 0.1)])
    == soul.advance(state, soul.Delta(0.3, -0.2, 0.1))
  assert after(state, [soul.SetContext(place)])
    == soul.advance(state, soul.Enter(place))
  assert after(state, [soul.Resonate(event)]) == soul.resonate(state, event)
  assert soul.resonate(state, event) != state

  let ticked = after(state, [soul.Tick(0.1)])
  let want = soul.advance(state, soul.Step(0.1))
  // The imprint holds vectors drawn by each process on its own.
  assert soul.SoulState(..ticked, imprint: want.imprint) == want
  assert ticked.tick_count == 41
}

/// Dying is a state, not the end of the process: she still answers.
pub fn die_and_rebirth_keep_the_process_and_the_id_test() {
  let state = soul.SoulState(..shaken(), id: 7)
  let dead = after(state, [soul.Die])
  assert dead == soul.death_state(state)
  assert !dead.alive

  let config = types.VivaConfig(..types.default_config("again"), life_number: 2)
  assert after(state, [soul.Die, soul.Rebirth(config)]) == soul.init(7, config)
}

pub fn body_stimulus_changes_only_the_body_test() {
  let state = shaken()
  list.each(
    [
      embodiment.Feed(0.1),
      embodiment.Rest(-0.2),
      embodiment.Energize(-0.3),
      embodiment.Pain(0.5),
    ],
    fn(what) {
      let body = embodiment.apply_stimulus(state.body, what)
      assert body != state.body
      assert after(state, [soul.ApplyBodyStimulus(what)])
        == soul.SoulState(..state, body: body)
    },
  )
}

/// Kept for the next tick, within the range of the sensors.
pub fn sensation_is_clamped_and_stored_test() {
  let state = shaken()
  let expect = fn(light, sound, want) {
    assert after(state, [
        soul.ReceiveSensation(light, sound, True, Some("Gabriel")),
      ])
      == soul.SoulState(..state, last_sensation: want)
  }
  expect(-1, 1024, soul.SensationInput(0, 1023, True, Some("Gabriel")))
  expect(1024, -1, soul.SensationInput(1023, 0, True, Some("Gabriel")))
  expect(300, 700, soul.SensationInput(300, 700, True, Some("Gabriel")))
}

/// What was queued before Stop is answered, what came after is not.
pub fn stop_ends_the_process_in_mailbox_order_test() {
  let assert Ok(actor) = soul.start_from_state(shaken())
  let assert Ok(pid) = process.subject_owner(actor)
  let monitor = process.monitor(pid)
  let replies = process.new_subject()
  process.send(actor, soul.Die)
  process.send(actor, soul.IsAlive(replies))
  process.send(actor, soul.Stop)
  process.send(actor, soul.IsAlive(replies))
  let down =
    process.new_selector()
    |> process.select_specific_monitor(monitor, fn(down) { down })
    |> process.selector_receive(1000)
  let assert Ok(process.ProcessDown(reason: process.Normal, ..)) = down
  assert drain(replies) == [False]
}

// --- Queries -----------------------------------------------------------------

/// Each query gives one answer, read from the current state, and leaves the
/// whole state as it was.
fn expect_answer(
  state: soul.SoulState,
  query: fn(Subject(a)) -> soul.Message,
  want: a,
) -> Nil {
  use actor <- with_actor(state)
  let reply = process.new_subject()
  process.send(actor, query(reply))
  assert soul.get_state(actor) == state
  assert drain(reply) == [want]
}

pub fn field_queries_answer_and_change_nothing_test() {
  let state = shaken()
  expect_answer(state, soul.GetPad, state.emotional.pad)
  expect_answer(state, soul.GetState, state)
  expect_answer(state, soul.GetGlyph, state.current_glyph)
  expect_answer(state, soul.GetKarmaBank, state.karma_bank)
  expect_answer(state, soul.GetBody, state.body)
  expect_answer(state, soul.GetSelfModel, state.self_model)
  expect_answer(state, soul.IsAlive, True)
  expect_answer(soul.death_state(state), soul.IsAlive, False)
}

pub fn snapshot_and_observation_test() {
  let state = shaken()
  let snapshot =
    types.VivaSnapshot(
      id: 1,
      pad: state.emotional.pad,
      glyph: state.current_glyph,
      alive: True,
      tick: 40,
      life_number: 1,
      age: state.age,
    )
  expect_answer(state, soul.GetSnapshot, snapshot)
  expect_answer(
    state,
    soul.Observe(False, _),
    soul.Observation(snapshot, False, False, None),
  )
  expect_answer(
    state,
    soul.Observe(True, _),
    soul.Observation(snapshot, False, False, Some(state)),
  )

  // The last second of a lifespan is still lived.
  let old = soul.SoulState(..state, lifespan: state.age)
  expect_answer(
    old,
    soul.Observe(False, _),
    soul.Observation(snapshot, False, False, None),
  )
  let starving =
    soul.SoulState(
      ..state,
      lifespan: state.age /. 2.0,
      body: embodiment.Body(
        ..state.body,
        energy: 0.0,
        satiety: 0.0,
        stress: 1.0,
      ),
    )
  assert embodiment.is_suffering(starving.body)
  expect_answer(
    starving,
    soul.Observe(False, _),
    soul.Observation(snapshot, True, True, None),
  )
}

pub fn computed_queries_answer_and_change_nothing_test() {
  let state = shaken()
  let feeling = viva_emotion.classify(state.emotional).emotion
  expect_answer(state, soul.GetEmotion, emotion.to_string(feeling))
  expect_answer(state, soul.WhoAmI, reflexivity.who_am_i(state.self_model))
  expect_answer(state, soul.Speak, inner_life.speak(state.inner_life))
  expect_answer(state, soul.GetMonologue, state.inner_life.monologue)

  let query = memory.GlyphQuery(state.current_glyph, state.context_glyph)
  list.each([0, 1, 5], fn(limit) {
    expect_answer(
      state,
      soul.Recall(limit, _),
      memory.recall(state.karma_bank, query, limit),
    )
  })
  // The context counts: what happened here comes before what is recent.
  let assert [here] = memory.recall(state.karma_bank, query, 1)
  let assert [latest, ..] = state.karma_bank.memories
  assert here.context_glyph == state.context_glyph && here != latest
}

/// Introspecting looks at the public self-model on the clock of the soul, and
/// unlike the inner voice it learns nothing from the look.
pub fn introspection_reads_the_soul_not_the_inner_life_test() {
  let state = shaken()
  let look = fn(self_model, tick) {
    reflexivity.introspect(
      self_model,
      state.emotional.pad,
      state.current_glyph,
      tick,
    )
  }
  let want = look(state.self_model, 40)
  assert want != look(state.inner_life.self_model, 40)
  assert want != look(state.self_model, state.inner_life.tick)
  expect_answer(state, soul.Introspect, want)
}

/// Callers sharing a subject get their answers in the order they asked.
pub fn replies_follow_mailbox_order_test() {
  let state = shaken()
  use actor <- with_actor(state)
  let replies = process.new_subject()
  let next = soul.advance(state, soul.Delta(2.0, -2.0, 2.0))
  process.send(actor, soul.GetPad(replies))
  process.send(actor, soul.ApplyDelta(2.0, -2.0, 2.0))
  process.send(actor, soul.GetPad(replies))
  assert soul.get_state(actor) == next
  assert next.emotional.pad != state.emotional.pad
  assert drain(replies) == [state.emotional.pad, next.emotional.pad]
}

// --- Inner voice -------------------------------------------------------------

fn reflection(state: soul.SoulState) -> inner_life.ReflectionWithVoice {
  inner_life.reflect_with_voice(
    state.inner_life,
    state.emotional.pad,
    state.current_glyph,
  )
}

/// The soul after listening to itself: a new inner life, and the self-model
/// that came with it. Neither its clock nor its narrative moves.
fn reflected(state: soul.SoulState) -> soul.SoulState {
  let inner_life = reflection(state).inner_life
  soul.SoulState(..state, inner_life:, self_model: inner_life.self_model)
}

pub fn inner_voice_answers_and_changes_the_soul_test() {
  let shaken = shaken()
  list.each([shaken, soul.death_state(shaken)], fn(state) {
    use actor <- with_actor(state)
    let voice = soul.get_inner_voice(actor)
    let next = soul.get_state(actor)
    assert voice == reflection(state).narration
    assert string.starts_with(voice, "Drift from baseline: ")

    assert next == reflected(state)
    // The inner self-model grew and replaced the public one.
    assert next.self_model == next.inner_life.self_model
    assert next.self_model.observations
      == state.inner_life.self_model.observations + 1
    assert next.inner_life.tick == state.inner_life.tick + 1
    assert next.tick_count == state.tick_count
    assert next.narrative == state.narrative

    // The insight is kept as a thought, but the caller only gets the narration.
    let assert Some(insight) = reflection(state).insight_text
    assert next.inner_life.monologue == [insight, ..state.inner_life.monologue]
    assert !string.contains(voice, insight)
  })
}

/// Within its normal range there is no insight, but listening still counts.
pub fn calm_inner_voice_still_observes_test() {
  let state = soul.init(1, types.default_config("calm"))
  assert reflection(state).insight_text == None
  let next = after(state, [soul.GetInnerVoice(process.new_subject())])
  assert next == reflected(state)
  assert next != state
  assert next.inner_life.monologue == state.inner_life.monologue
}

/// Each voice hears the soul that the previous one left behind.
pub fn inner_voices_accumulate_test() {
  let state = shaken()
  let once = reflected(state)
  let twice = reflected(once)
  assert reflection(state).narration != reflection(once).narration

  let voices = process.new_subject()
  assert after(state, list.repeat(soul.GetInnerVoice(voices), 3))
    == reflected(twice)
  assert drain(voices)
    == list.map([state, once, twice], fn(s) { reflection(s).narration })
}

/// What was asked before the voice sees the old soul, what was asked after it
/// sees the new one, and every answer keeps its place in the queue.
pub fn inner_voice_keeps_its_place_in_the_mailbox_test() {
  let state = shaken()
  let next = reflected(state)
  let spoken = fn(s: soul.SoulState) { inner_life.speak(s.inner_life) }
  assert spoken(state) != spoken(next)

  let texts = process.new_subject()
  let models = process.new_subject()
  let thoughts = process.new_subject()
  assert after(state, [
      soul.Speak(texts),
      soul.GetSelfModel(models),
      soul.GetMonologue(thoughts),
      soul.GetInnerVoice(texts),
      soul.Speak(texts),
      soul.GetSelfModel(models),
      soul.GetMonologue(thoughts),
    ])
    == next
  assert drain(texts)
    == [spoken(state), reflection(state).narration, spoken(next)]
  assert drain(models) == [state.self_model, next.self_model]
  assert drain(thoughts)
    == [state.inner_life.monologue, next.inner_life.monologue]
}
