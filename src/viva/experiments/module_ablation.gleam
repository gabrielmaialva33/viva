//// Which modules change what a soul does? A 2^4 factorial over memory, body,
//// resonance and cusp, with identical random streams in every condition.
////
//// All modules off is a plain Ornstein-Uhlenbeck affect model. A factorial
//// also measures coupling: an interaction is an effect that no module has on
//// its own.
////
//// Two protocols:
//// - Field: four places, safe or hostile, with or without food. A soul leaves
////   a place only because of what it feels, relative to its own recent mood.
////   No module is consulted directly, so it can only act through emotion.
//// - Trauma: one soul is hurt while its twin, with the same noise, is not.
////   Everything reported is the difference between the twins.

import gleam/erlang/process
import gleam/float
import gleam/int
import gleam/io
import gleam/list
import gleam/result
import gleam/string
import viva/embodied/embodiment
import viva/infra/supervisor
import viva/memory/narrative
import viva/soul/inner_life
import viva/soul/soul.{type SoulState}
import viva/types
import viva/utils/range
import viva_emotion
import viva_emotion/dynamics
import viva_emotion/stimulus
import viva_glyph/glyph.{type Glyph}
import viva_math/random.{type Seed}

/// Modules that may influence emotion.
pub type Modules {
  Modules(
    memory: Bool,
    body: Bool,
    resonance: Bool,
    cusp: Bool,
    /// Memories are kept but every place looks the same. Separates knowing
    /// where it hurt from merely being changed by the past.
    place_blind: Bool,
    /// Calm time in a place can hold back its bad memories. Off in the
    /// factorial, which studies the four modules above.
    healing: Bool,
  )
}

/// Size of an experiment. Seconds are simulated, at the production 10 Hz.
pub type Plan {
  Plan(
    first_seed: Int,
    seeds: Int,
    field_seconds: Int,
    souls: Int,
    /// Hostile places stop hurting halfway. Nobody tells the souls.
    danger_ends: Bool,
    /// Chance per second of being hurt in a hostile place
    harm_chance: Float,
  )
}

/// Named outcomes of one condition under one seed.
pub type Run {
  Run(seed: Int, modules: Modules, metrics: List(#(String, Float)))
}

/// Mean paired effect across seeds and its standard error.
pub type Effect {
  Effect(factors: String, metric: String, mean: Float, error: Float)
}

@internal
pub const hz = 10

@internal
pub const dt = 0.1

/// Diffusion makes seeds differ; the same sigma is used by the parity ablation.
const noise_sigma = 0.05

const event_chance = 0.05

/// Chance per second of leaving when mood is far below its own average.
const max_leave_chance = 0.1

const mood_sharpness = 20.0

/// Seconds of the running average a soul compares its mood with.
const habit_time = 600.0

// =============================================================================
// CONDITIONS
// =============================================================================

/// The sixteen combinations, all off first and all on last.
pub fn conditions() -> List(Modules) {
  use memory <- list.flat_map([False, True])
  use body <- list.flat_map([False, True])
  use resonance <- list.flat_map([False, True])
  use cusp <- list.map([False, True])
  Modules(memory:, body:, resonance:, cusp:, place_blind: False, healing: False)
}

/// The whole soul, unable to tell places apart. Not part of the factorial.
pub const control =
  Modules(
    memory: True,
    body: True,
    resonance: True,
    cusp: True,
    place_blind: True,
    healing: False,
  )

/// Letters of the active modules, `-` when all are off.
pub fn label(modules: Modules) -> String {
  let text =
    [
      #(modules.memory, "M"),
      #(modules.body, "B"),
      #(modules.resonance, "R"),
      #(modules.cusp, "C"),
    ]
    |> list.filter(fn(pair) { pair.0 })
    |> list.map(fn(pair) { pair.1 })
    |> string.concat
  case text {
    "" -> "-"
    _ if modules.place_blind -> text <> "*"
    _ if modules.healing -> text <> "+healing"
    _ -> text
  }
}

fn born(id: Int, seed: Int, modules: Modules) -> SoulState {
  awaken(
    id,
    types.VivaConfig(
      ..types.default_config("module-" <> int.to_string(id)),
      noise_sigma: noise_sigma,
      seed: seed * 1000 + id,
      memory_influence: case modules.memory {
        True -> types.default_memory_influence
        False -> 0.0
      },
      healing: modules.healing,
      body_influence: case modules.body {
        True -> 1.0
        False -> 0.0
      },
    ),
    modules,
  )
}

fn awaken(id: Int, config: types.VivaConfig, modules: Modules) -> SoulState {
  let state = soul.init(id, config) |> without_narrative
  case modules.cusp {
    True -> state
    False -> {
      // Below the PAD floor, so the jump can never trigger.
      let dynamics =
        dynamics.DynamicsConfig(
          ..state.emotional.config,
          cusp_pleasure_trigger: -2.0,
        )
      soul.SoulState(
        ..state,
        emotional: viva_emotion.EmotionalState(
          ..state.emotional,
          config: dynamics,
        ),
      )
    }
  }
}

/// Narrative never feeds emotion, but its upkeep is most of the cost of a step.
fn without_narrative(state: SoulState) -> SoulState {
  let empty = narrative.new_with_config(narrative_off)
  soul.SoulState(
    ..state,
    narrative: empty,
    inner_life: inner_life.InnerLife(..state.inner_life, narrative: empty),
  )
}

const narrative_off =
  narrative.NarrativeConfig(
    max_links: 0,
    min_strength: 0.1,
    decay_rate: 0.001,
    reinforce_rate: 0.2,
  )

@internal
pub fn pleasure(state: SoulState) -> Float {
  viva_emotion.get_pad(state.emotional).pleasure
}

/// One production tick for a group: everyone steps, then resonates.
fn tick(
  states: List(SoulState),
  modules: Modules,
  now: Int,
) -> List(SoulState) {
  let states = list.map(states, soul.advance(_, soul.Step(dt)))
  case modules.resonance {
    False -> states
    True -> {
      let #(_, events) =
        supervisor.propagate_snapshots(list.map(states, soul.snapshot), now)
      list.map(states, fn(state) {
        list.fold(events, state, fn(state, event) {
          case event.target == state.id {
            True -> soul.resonate(state, event)
            False -> state
          }
        })
      })
    }
  }
}

fn second(
  states: List(SoulState),
  modules: Modules,
  now: Int,
) -> List(SoulState) {
  list.fold(range.range_inclusive(0, hz - 1), states, fn(states, i) {
    tick(states, modules, now * hz + i)
  })
}

// =============================================================================
// FIELD
// =============================================================================

/// A soul in the field, with what was observed of it.
@internal
pub type Dweller {
  Dweller(
    state: SoulState,
    /// 0 safe and barren, 1 safe with food, 2 hostile and barren,
    /// 3 hostile with food
    place: Int,
    habit: Float,
    world: Seed,
    alive_for: Int,
    dead: Bool,
    hostile_seconds: Int,
    harms: Int,
    harmed_here: Bool,
    hostile_exits: Int,
    unharmed_exits: Int,
    hungry_seconds: Int,
    mood: Float,
    /// Seconds alive and seconds in (formerly) hostile places, second half
    late_seconds: Int,
    late_hostile_seconds: Int,
    /// Safe and hostile places trade roles
    swapped: Bool,
  )
}

@internal
pub fn is_hostile(d: Dweller) -> Bool {
  { d.place >= 2 } != d.swapped
}

/// How a place looks to a soul.
@internal
pub fn place_glyph(place: Int) -> Glyph {
  let token = place * 60 + 10
  glyph.new([token, token, token, token])
}

fn move_to(state: SoulState, place: Int, modules: Modules) -> SoulState {
  let context = case modules.place_blind {
    True -> place_glyph(0)
    False -> place_glyph(place)
  }
  let food = case place % 2 {
    1 -> 1.0
    _ -> 0.0
  }
  let state = soul.advance(state, soul.Enter(context))
  soul.SoulState(
    ..state,
    body: embodiment.apply_stimulus(state.body, embodiment.FoodSupply(food)),
  )
}

fn settle(
  state: SoulState,
  world: Seed,
  modules: Modules,
  swapped: Bool,
) -> Dweller {
  let place = state.id % 4
  Dweller(
    state: move_to(state, place, modules),
    place: place,
    habit: pleasure(state),
    world: world,
    alive_for: 0,
    dead: False,
    hostile_seconds: 0,
    harms: 0,
    harmed_here: False,
    hostile_exits: 0,
    unharmed_exits: 0,
    hungry_seconds: 0,
    mood: 0.0,
    late_seconds: 0,
    late_hostile_seconds: 0,
    swapped: swapped,
  )
}

@internal
pub fn settlers(plan: Plan, seed: Int, modules: Modules) -> List(Dweller) {
  use id <- list.map(range.range_inclusive(1, plan.souls))
  let world = random.from_int(seed * 1000 + 500 + id)
  settle(born(id, seed, modules), world, modules, False)
}

fn field(plan: Plan, seed: Int, modules: Modules) -> List(#(String, Float)) {
  let dwellers = settlers(plan, seed, modules)
  let dwellers =
    list.fold(
      range.range_inclusive(1, plan.field_seconds),
      dwellers,
      fn(dwellers, now) { field_second(dwellers, modules, now, plan) },
    )
  field_metrics(plan, dwellers)
}

/// Outcomes of a finished field.
@internal
pub fn field_metrics(
  plan: Plan,
  dwellers: List(Dweller),
) -> List(#(String, Float)) {
  let sum = fn(read: fn(Dweller) -> Int) {
    int.to_float(int.sum(list.map(dwellers, read)))
  }
  let lived = sum(fn(d) { d.alive_for })
  let souls = int.to_float(plan.souls)
  [
    #("survival", lived /. { souls *. int.to_float(plan.field_seconds) }),
    #("hostile_share", ratio(sum(fn(d) { d.hostile_seconds }), lived)),
    #("harms_per_hour", ratio(sum(fn(d) { d.harms }) *. 3600.0, lived)),
    #("hungry_share", ratio(sum(fn(d) { d.hungry_seconds }), lived)),
    #("mood", ratio(float.sum(list.map(dwellers, fn(d) { d.mood })), lived)),
    ..list.flatten([
      observed(
        "left_before_harm",
        sum(fn(d) { d.unharmed_exits }),
        sum(fn(d) { d.hostile_exits }),
      ),
      observed(
        "late_hostile_share",
        sum(fn(d) { d.late_hostile_seconds }),
        sum(fn(d) { d.late_seconds }),
      ),
    ])
  ]
}

/// A share nobody lived to show is missing, not zero.
fn observed(name: String, part: Float, whole: Float) -> List(#(String, Float)) {
  case whole >. 0.0 {
    True -> [#(name, part /. whole)]
    False -> []
  }
}

/// Every metric seen in any run, in order of first appearance.
fn metric_names(runs: List(Run)) -> List(String) {
  runs
  |> list.flat_map(fn(r) { list.map(r.metrics, fn(m) { m.0 }) })
  |> list.unique
}

@internal
pub fn ratio(a: Float, b: Float) -> Float {
  case b >. 0.0 {
    True -> a /. b
    False -> 0.0
  }
}

fn field_second(
  dwellers: List(Dweller),
  modules: Modules,
  now: Int,
  plan: Plan,
) -> List(Dweller) {
  let dwellers = act(dwellers, modules, now, plan)
  witness(dwellers, second(living(dwellers), modules, now), now, plan)
}

/// The first part of a second: who is alive may leave, then the place acts.
@internal
pub fn act(
  dwellers: List(Dweller),
  modules: Modules,
  now: Int,
  plan: Plan,
) -> List(Dweller) {
  let danger = !{ is_late(now, plan) && plan.danger_ends }
  use d <- list.map(dwellers)
  case d.dead {
    True -> d
    False -> d |> wander(modules, danger) |> happen(danger, plan.harm_chance)
  }
}

@internal
pub fn living(dwellers: List(Dweller)) -> List(SoulState) {
  list.filter(dwellers, fn(d) { !d.dead }) |> list.map(fn(d) { d.state })
}

/// The last part of a second: what the living became.
@internal
pub fn witness(
  dwellers: List(Dweller),
  living: List(SoulState),
  now: Int,
  plan: Plan,
) -> List(Dweller) {
  use d <- list.map(dwellers)
  case list.find(living, fn(state) { state.id == d.state.id }) {
    Error(_) -> d
    Ok(state) -> observe(Dweller(..d, state: state), is_late(now, plan))
  }
}

fn is_late(now: Int, plan: Plan) -> Bool {
  now * 2 > plan.field_seconds
}

fn wander(d: Dweller, modules: Modules, danger: Bool) -> Dweller {
  // Always draw, so every condition consumes the same random stream.
  let #(leave, world) = random.uniform(d.world)
  let #(where, world) = random.uniform(world)
  let d = Dweller(..d, world: world)
  let gap = d.habit -. pleasure(d.state)
  let chance =
    max_leave_chance
    /. { 1.0 +. float.exponential(0.0 -. mood_sharpness *. gap) }
  case leave <. chance {
    False -> d
    True -> {
      let place = { d.place + 1 + float.truncate(where *. 3.0) } % 4
      let #(exits, unharmed) = case is_hostile(d) && danger, d.harmed_here {
        True, False -> #(1, 1)
        True, True -> #(1, 0)
        False, _ -> #(0, 0)
      }
      Dweller(
        ..d,
        state: move_to(d.state, place, modules),
        place: place,
        harmed_here: False,
        hostile_exits: d.hostile_exits + exits,
        unharmed_exits: d.unharmed_exits + unharmed,
      )
    }
  }
}

fn happen(d: Dweller, danger: Bool, harm_chance: Float) -> Dweller {
  let #(event, world) = random.uniform(d.world)
  let #(kind, world) = random.uniform(world)
  let d = Dweller(..d, world: world)
  let danger = is_hostile(d) && danger
  let chance = case danger {
    True -> harm_chance
    False -> event_chance
  }
  case event <. chance, danger {
    False, _ -> d
    True, True -> {
      let felt = case kind <. 0.5 {
        True -> stimulus.Threat
        False -> stimulus.Rejection
      }
      let state = soul.advance(d.state, soul.Stimulate(felt, 0.8))
      Dweller(
        ..d,
        state: soul.SoulState(
          ..state,
          body: embodiment.apply_stimulus(state.body, embodiment.Pain(0.1)),
        ),
        harms: d.harms + 1,
        harmed_here: True,
      )
    }
    True, False -> {
      let felt = case kind <. 0.5 {
        True -> stimulus.Companionship
        False -> stimulus.Safety
      }
      Dweller(..d, state: soul.advance(d.state, soul.Stimulate(felt, 0.8)))
    }
  }
}

fn observe(d: Dweller, late: Bool) -> Dweller {
  let mood = pleasure(d.state)
  let one = fn(condition) {
    case condition {
      True -> 1
      False -> 0
    }
  }
  Dweller(
    ..d,
    habit: d.habit +. { mood -. d.habit } /. habit_time,
    alive_for: d.alive_for + 1,
    // Same rule as the supervisor, without rebirth.
      dead: mood <. -0.7 || embodiment.is_suffering(d.state.body),
    hostile_seconds: d.hostile_seconds + one(is_hostile(d)),
    hungry_seconds: d.hungry_seconds
      + one(embodiment.satiety(d.state.body) <. 0.3),
    mood: d.mood +. mood,
    late_seconds: d.late_seconds + one(late),
    late_hostile_seconds: d.late_hostile_seconds + one(late && is_hostile(d)),
  )
}

// =============================================================================
// LIVES
// =============================================================================

/// A second life after a first one that is the same in every arm.
@internal
pub type Afterlife(context) {
  Afterlife(
    dwellers: List(Dweller),
    /// Soul-seconds, hostile seconds, harms and deaths of the first `early`
    /// seconds
    early_lived: Int,
    early_hostile: Int,
    early_harms: Int,
    early_deaths: Int,
    deaths: Int,
    /// Souls that did not come back
    gone: List(Int),
    /// What one death leaves to the next, such as the Creator
    context: context,
  )
}

/// How a soul leaves one life and enters the next. An error is a soul that
/// does not come back.
@internal
pub type Passage(context) =
  fn(context, SoulState) -> #(context, Result(SoulState, Nil))

/// How long a newcomer counts as new, in seconds.
const early = 600

/// Every soul lives, dies and goes through `passage`. In the second life a
/// death is followed by another passage at once.
@internal
pub fn afterlife(
  plan: Plan,
  first_life: List(Dweller),
  modules: Modules,
  swapped: Bool,
  context: context,
  passage: Passage(context),
) -> Afterlife(context) {
  let #(context, reborn) =
    list.map_fold(first_life, context, fn(context, d) {
      case passage(context, d.state) {
        #(context, Ok(state)) -> #(
          context,
          settle(state, d.world, modules, swapped),
        )
        #(context, Error(_)) -> #(
          context,
          Dweller(..settle(d.state, d.world, modules, swapped), dead: True),
        )
      }
    })
  let start = Afterlife(reborn, 0, 0, 0, 0, 0, dead_ids(reborn), context)
  use acc, now <- list.fold(range.range_inclusive(1, plan.field_seconds), start)
  let dwellers = field_second(acc.dwellers, modules, now, plan)
  // The others that are dead left before this second.
  let died =
    list.filter(dead_ids(dwellers), fn(id) { !list.contains(acc.gone, id) })
  let deaths = acc.deaths + list.length(died)
  let total = fn(read: fn(Dweller) -> Int) { int.sum(list.map(dwellers, read)) }
  let acc = case now == early {
    True ->
      Afterlife(
        ..acc,
        early_lived: total(fn(d) { d.alive_for }),
        early_hostile: total(fn(d) { d.hostile_seconds }),
        early_harms: total(fn(d) { d.harms }),
        early_deaths: deaths,
      )
    False -> acc
  }
  let #(context, dwellers) =
    list.map_fold(dwellers, acc.context, fn(context, d) {
      case list.contains(died, d.state.id) {
        False -> #(context, d)
        True ->
          case passage(context, d.state) {
            #(context, Error(_)) -> #(context, d)
            #(context, Ok(state)) -> {
              let next = settle(state, d.world, modules, swapped)
              #(
                context,
                Dweller(
                  ..d,
                  state: next.state,
                  place: next.place,
                  habit: next.habit,
                  harmed_here: False,
                  dead: False,
                ),
              )
            }
          }
      }
    })
  Afterlife(..acc, dwellers:, deaths:, gone: dead_ids(dwellers), context:)
}

fn dead_ids(dwellers: List(Dweller)) -> List(Int) {
  dwellers |> list.filter(fn(d) { d.dead }) |> list.map(fn(d) { d.state.id })
}

/// Outcomes of a second life.
@internal
pub fn afterlife_metrics(after: Afterlife(context)) -> List(#(String, Float)) {
  let sum = fn(read: fn(Dweller) -> Int) {
    int.to_float(int.sum(list.map(after.dwellers, read)))
  }
  let lived = sum(fn(d) { d.alive_for })
  let newcomer = int.to_float(after.early_lived)
  [
    #("early_hostile_share", ratio(int.to_float(after.early_hostile), newcomer)),
    #(
      "early_harms_per_hour",
      ratio(int.to_float(after.early_harms) *. 3600.0, newcomer),
    ),
    #("hostile_share", ratio(sum(fn(d) { d.hostile_seconds }), lived)),
    #(
      "late_hostile_share",
      ratio(
        sum(fn(d) { d.late_hostile_seconds }),
        sum(fn(d) { d.late_seconds }),
      ),
    ),
    #("harms_per_hour", ratio(sum(fn(d) { d.harms }) *. 3600.0, lived)),
    #("deaths_per_hour", ratio(int.to_float(after.deaths) *. 3600.0, lived)),
    #(
      "mood",
      ratio(float.sum(list.map(after.dwellers, fn(d) { d.mood })), lived),
    ),
  ]
}

/// The config the supervisor gives an heir, without bardo or Creator, and with
/// a noise stream of its own.
fn rebirth(state: SoulState, seed: Int, modules: Modules) -> SoulState {
  let config =
    types.config_from_seed(
      state.name,
      state.life_number + 1,
      0.5,
      0.0,
      [state.current_glyph],
      [],
    )
  awaken_next(state, soul.heir(state, config), seed, modules)
}

/// Start the life after `state`, with the noise of this seed, soul and life.
@internal
pub fn awaken_next(
  state: SoulState,
  config: types.VivaConfig,
  seed: Int,
  modules: Modules,
) -> SoulState {
  // Its own life count: the deaths of others must not change its noise.
  let seed = seed * 1000 + state.id + state.life_number * 1_000_000
  awaken(state.id, types.VivaConfig(..config, noise_sigma:, seed:), modules)
}

/// Does a remembered life help the next one, and what does it cost when the
/// world has changed? The first legacy is the reference of the others.
pub fn print_lives(plan: Plan, legacies: List(Int)) -> Nil {
  let legacies = list.unique(legacies)
  in_parallel(
    range.range_inclusive(plan.first_seed, plan.first_seed + plan.seeds - 1),
    lives(plan, legacies, _),
  )
  |> list.flatten
  |> lives_rows(legacies, _)
  |> list.each(io.println)
}

/// Whether the second world is swapped, and how many memories were carried.
@internal
pub type Arm =
  #(Bool, Int)

fn arms(legacies: List(Int)) -> List(Arm) {
  use swapped <- list.flat_map([False, True])
  use legacy <- list.map(legacies)
  #(swapped, legacy)
}

/// One seed: a first life, then a second one in every arm.
@internal
pub fn lives(plan: Plan, legacies: List(Int), seed: Int) -> List(#(Arm, Run)) {
  let first_life = first_life(plan, seed)
  use #(swapped, legacy) <- list.map(arms(legacies))
  let after =
    afterlife(plan, first_life, healed, swapped, Nil, fn(_, state) {
      let state = soul.SoulState(..state, legacy: legacy)
      #(Nil, Ok(rebirth(state, seed, healed)))
    })
  #(#(swapped, legacy), Run(seed, healed, afterlife_metrics(after)))
}

/// The life that every arm of a seed shares.
@internal
pub fn first_life(plan: Plan, seed: Int) -> List(Dweller) {
  list.fold(
    range.range_inclusive(1, plan.field_seconds),
    settlers(plan, seed, healed),
    fn(dwellers, now) { field_second(dwellers, healed, now, plan) },
  )
}

/// The whole CSV of the lives experiment.
@internal
pub fn lives_rows(
  legacies: List(Int),
  results: List(#(Arm, Run)),
) -> List(String) {
  let runs_of = fn(arm) {
    list.filter_map(results, fn(r) {
      case r.0 == arm {
        True -> Ok(r.1)
        False -> Error(Nil)
      }
    })
  }
  let rows = {
    use #(swapped, legacy) <- list.flat_map(arms(legacies))
    let world = case swapped {
      True -> "swapped"
      False -> "same"
    }
    let own = runs_of(#(swapped, legacy))
    let name = int.to_string(legacy)
    let means =
      list.map(summary(own), fn(m) { row([world, name, m.0], m.1, m.2) })
    let gains = case legacies {
      [reference, ..] if reference != legacy ->
        list.map(paired(own, runs_of(#(swapped, reference))), fn(m) {
          row([world, name <> "-" <> int.to_string(reference), m.0], m.1, m.2)
        })
      _ -> []
    }
    list.append(means, gains)
  }
  ["world,legacy,metric,mean,standard_error", ..rows]
}

// =============================================================================
// TRAUMA
// =============================================================================

@internal
pub const warm_up = 120

const away_at = 1200

const return_at = 1500

@internal
pub const trauma_seconds = 1560

const group = 4

fn trauma(seed: Int, modules: Modules) -> List(#(String, Float)) {
  let hurt = trauma_trace(seed, modules, True)
  let spared = trauma_trace(seed, modules, False)
  trauma_metrics(spared: spared, hurt: hurt)
}

/// The difference between the twins, from what `trauma_trace` returns.
@internal
pub fn trauma_metrics(
  spared spared: List(#(Float, Float)),
  hurt hurt: List(#(Float, Float)),
) -> List(#(String, Float)) {
  // Positive means worse off than the untouched twin.
  let gaps =
    list.zip(spared, hurt)
    |> list.index_map(fn(pair, i) {
      let #(#(own, others), #(own_hurt, others_hurt)) = pair
      #(i + 1, own -. own_hurt, others -. others_hurt)
    })
  let between = fn(from, to) {
    list.filter(gaps, fn(g) { g.0 > from && g.0 <= to })
  }
  let mean = fn(rows, read) {
    ratio(float.sum(list.map(rows, read)), int.to_float(list.length(rows)))
  }
  let aftermath = between(0, away_at)
  [
    #(
      "recovery_seconds",
      list.fold(aftermath, 0.0, fn(last, g) {
        case float.absolute_value(g.1) >. 0.05 {
          True -> int.to_float(g.0)
          False -> last
        }
      }),
    ),
    #("lasting_harm", mean(aftermath, fn(g) { g.1 })),
    #("contagion", mean(aftermath, fn(g) { g.2 })),
    #("return_echo", mean(between(return_at, trauma_seconds), fn(g) { g.1 })),
  ]
}

/// Per second after the blow: pleasure of the first soul and of the others.
@internal
pub fn trauma_trace(
  seed: Int,
  modules: Modules,
  hurt: Bool,
) -> List(#(Float, Float)) {
  let start =
    list.fold(
      range.range_inclusive(1, warm_up),
      trauma_group(seed, modules),
      fn(states, now) { second(states, modules, now) },
    )
  let #(_, trace) =
    list.fold(
      range.range_inclusive(1, trauma_seconds),
      #(start, []),
      fn(acc, now) {
        let states =
          trauma_event(acc.0, modules, now, hurt)
          |> second(modules, warm_up + now)
        #(states, [trauma_reading(states), ..acc.1])
      },
    )
  list.reverse(trace)
}

/// The group of the trauma protocol before its warm-up.
@internal
pub fn trauma_group(seed: Int, modules: Modules) -> List(SoulState) {
  use id <- list.map(range.range_inclusive(1, group))
  move_to(born(id, seed + 500_000, modules), 1, modules)
}

/// What happens at the start of a second after the warm-up: the blows, if any,
/// and the two moves of the whole group.
@internal
pub fn trauma_event(
  states: List(SoulState),
  modules: Modules,
  now: Int,
  hurt: Bool,
) -> List(SoulState) {
  case now {
    1 | 3 | 5 if hurt ->
      list.map(states, fn(state) {
        case state.id {
          1 -> soul.advance(state, soul.Stimulate(stimulus.NearDeath, 0.8))
          _ -> state
        }
      })
    _ if now == away_at -> list.map(states, move_to(_, 0, modules))
    _ if now == return_at -> list.map(states, move_to(_, 1, modules))
    _ -> states
  }
}

/// Pleasure of the first soul and mean of the others.
@internal
pub fn trauma_reading(states: List(SoulState)) -> #(Float, Float) {
  let #(own, others) = list.partition(states, fn(s) { s.id == 1 })
  let mean = fn(states) {
    ratio(
      float.sum(list.map(states, pleasure)),
      int.to_float(list.length(states)),
    )
  }
  #(mean(own), mean(others))
}

// =============================================================================
// EXPERIMENT
// =============================================================================

/// Run every condition for every seed, each in its own process.
pub fn run(plan: Plan) -> List(Run) {
  run_conditions(plan, [control, ..conditions()])
}

fn run_conditions(plan: Plan, tested: List(Modules)) -> List(Run) {
  use #(seed, modules) <- in_parallel(jobs(plan, tested))
  measure(plan, seed, modules)
}

/// Every seed under every condition, in the order `effects` adds them.
@internal
pub fn jobs(plan: Plan, tested: List(Modules)) -> List(#(Int, Modules)) {
  let tested =
    list.sort(tested, fn(a, b) { string.compare(label(a), label(b)) })
  use seed <- list.flat_map(range.range_inclusive(
    plan.first_seed,
    plan.first_seed + plan.seeds - 1,
  ))
  list.map(tested, fn(modules) { #(seed, modules) })
}

/// One seed under one condition: both protocols.
@internal
pub fn measure(plan: Plan, seed: Int, modules: Modules) -> Run {
  Run(
    seed,
    modules,
    list.append(field(plan, seed, modules), trauma(seed, modules)),
  )
}

/// One process per job; results keep the order of the jobs, because sums of
/// floats depend on their order.
@internal
pub fn in_parallel(jobs: List(a), work: fn(a) -> b) -> List(b) {
  let inbox = process.new_subject()
  list.index_map(jobs, fn(job, i) {
    process.spawn(fn() { process.send(inbox, #(i, work(job))) })
  })
  jobs
  |> list.map(fn(_) { process.receive_forever(inbox) })
  |> list.sort(fn(a, b) { int.compare(a.0, b.0) })
  |> list.map(fn(pair) { pair.1 })
}

/// Main effects and interactions as paired contrasts, one value per seed.
/// A main effect is mean(on) - mean(off).
pub fn effects(runs: List(Run)) -> List(Effect) {
  let runs = list.filter(runs, fn(r) { !r.modules.place_blind })
  let seeds = list.unique(list.map(runs, fn(r) { r.seed }))
  let metrics = metric_names(runs)
  use metric <- list.flat_map(metrics)
  use factors <- list.map(list.drop(conditions(), 1))
  let contrasts =
    list.map(seeds, fn(seed) {
      list.fold(runs, 0.0, fn(total, r) {
        case r.seed == seed, list.key_find(r.metrics, metric) {
          True, Ok(value) -> total +. sign(factors, r.modules) *. value /. 8.0
          _, _ -> total
        }
      })
    })
  let #(mean, error) = mean_and_error(contrasts)
  Effect(label(factors), metric, mean, error)
}

fn sign(factors: Modules, on: Modules) -> Float {
  let one = fn(used, active) {
    case used, active {
      True, False -> -1.0
      _, _ -> 1.0
    }
  }
  one(factors.memory, on.memory)
  *. one(factors.body, on.body)
  *. one(factors.resonance, on.resonance)
  *. one(factors.cusp, on.cusp)
}

/// Mean and its standard error, which is zero for a single value.
@internal
pub fn mean_and_error(values: List(Float)) -> #(Float, Float) {
  let n = int.to_float(list.length(values))
  let mean = ratio(float.sum(values), n)
  let squares =
    float.sum(list.map(values, fn(v) { { v -. mean } *. { v -. mean } }))
  let error = case float.square_root(ratio(squares, n *. { n -. 1.0 })) {
    Ok(error) -> error
    Error(_) -> 0.0
  }
  #(mean, error)
}

/// Whole soul minus its place-blind control, paired by seed.
pub fn place_knowledge(runs: List(Run)) -> List(Effect) {
  compare(runs, "place", Modules(..control, place_blind: False), control)
}

/// One condition minus another, paired by seed.
fn compare(
  runs: List(Run),
  name: String,
  treated: Modules,
  reference: Modules,
) -> List(Effect) {
  let runs_of = fn(modules) {
    list.filter(runs, fn(r) { r.modules == modules })
  }
  paired(runs_of(treated), runs_of(reference))
  |> list.map(fn(m) { Effect(name, m.0, m.1, m.2) })
}

/// Mean difference of every metric, and its standard error.
@internal
pub fn paired(
  treated: List(Run),
  reference: List(Run),
) -> List(#(String, Float, Float)) {
  use metric <- list.map(metric_names(reference))
  let differences =
    list.filter_map(reference, fn(r) {
      use t <- result.try(list.find(treated, fn(t) { t.seed == r.seed }))
      use after <- result.try(list.key_find(t.metrics, metric))
      use before <- result.map(list.key_find(r.metrics, metric))
      after -. before
    })
  let #(mean, error) = mean_and_error(differences)
  #(metric, mean, error)
}

/// Does healing find places that became safe without trusting dangerous ones?
/// Four worlds: danger that stays or ends, frequent or rare.
pub fn print_healing(plan: Plan) -> Nil {
  io.println("world,condition,metric,mean,standard_error")
  use world <- list.each(healing_worlds(plan))
  let runs = run_conditions(world.1, healing_conditions)
  list.each(healing_rows(world.0, runs), io.println)
}

const whole =
  Modules(
    memory: True,
    body: True,
    resonance: True,
    cusp: True,
    place_blind: False,
    healing: False,
  )

/// The whole soul as it is today.
@internal
pub const healed =
  Modules(
    memory: True,
    body: True,
    resonance: True,
    cusp: True,
    place_blind: False,
    healing: True,
  )

/// Without healing, with healing, and unable to tell places apart.
@internal
pub const healing_conditions = [whole, healed, control]

/// The four worlds by name, in the order of the report.
@internal
pub fn healing_worlds(plan: Plan) -> List(#(String, Plan)) {
  use danger_ends <- list.flat_map([False, True])
  use harm_chance <- list.map([0.05, 0.01])
  let name = case danger_ends {
    True -> "ends"
    False -> "stays"
  }
  #(
    name <> "@" <> float.to_string(harm_chance),
    Plan(..plan, danger_ends: danger_ends, harm_chance: harm_chance),
  )
}

/// The CSV lines of one world.
@internal
pub fn healing_rows(world: String, runs: List(Run)) -> List(String) {
  let conditions = {
    use modules <- list.flat_map(healing_conditions)
    let own = list.filter(runs, fn(r) { r.modules == modules })
    use m <- list.map(summary(own))
    row([world, label(modules), m.0], m.1, m.2)
  }
  let effects = {
    use e <- list.map(compare(runs, "healing-today", healed, whole))
    row([world, e.factors, e.metric], e.mean, e.error)
  }
  list.append(conditions, effects)
}

/// Mean of every metric, and its standard error.
@internal
pub fn summary(runs: List(Run)) -> List(#(String, Float, Float)) {
  use name <- list.map(metric_names(runs))
  let #(mean, error) =
    mean_and_error(
      list.filter_map(runs, fn(r) { list.key_find(r.metrics, name) }),
    )
  #(name, mean, error)
}

/// Print condition means, then effects with their standard errors.
pub fn print(plan: Plan) -> Nil {
  list.each(module_rows(run(plan)), io.println)
}

/// The whole CSV of the factorial.
@internal
pub fn module_rows(runs: List(Run)) -> List(String) {
  let means = {
    use modules <- list.flat_map(list.append(conditions(), [control]))
    let own = list.filter(runs, fn(r) { r.modules == modules })
    use m <- list.map(summary(own))
    row([label(modules), m.0], m.1, m.2)
  }
  let effects = {
    use e <- list.map(list.append(effects(runs), place_knowledge(runs)))
    row([e.factors, e.metric], e.mean, e.error)
  }
  list.flatten([
    ["condition,metric,mean,standard_error"],
    means,
    ["effect,metric,mean,standard_error"],
    effects,
  ])
}

/// One CSV line.
@internal
pub fn row(names: List(String), mean: Float, error: Float) -> String {
  string.join(names, ",")
  <> ","
  <> float.to_string(float.to_precision(mean, 5))
  <> ","
  <> float.to_string(float.to_precision(error, 5))
}
