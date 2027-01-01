//// One soul in a small world, for the home page.
////
//// Everything she feels comes from `soul.advance`, the same function the demo
//// and the experiments run. This module only adds the world around her, with
//// the rules of the field experiment in `viva/experiments/module_ablation`:
//// four places, two of them dangerous, and a soul that leaves when it feels
//// worse than usual.

import gleam/float
import gleam/int
import gleam/list
import gleam/result
import viva/embodied/embodiment
import viva/memory/narrative
import viva/memory/safety
import viva/soul/inner_life
import viva/soul/soul.{type SoulState}
import viva/types
import viva/utils/seeds
import viva_emotion
import viva_emotion/stimulus
import viva_glyph/glyph.{type Glyph}
import viva_math/random.{type Seed}

/// Steps per simulated second, as in production.
const hz = 10

const dt = 0.1

const noise_sigma = 0.05

/// Chance per second that something happens to her in any place.
const event_chance = 0.05

const max_leave_chance = 0.1

const mood_sharpness = 20.0

/// Seconds of the running average she compares her mood with.
const habit_time = 600.0

/// Pleasure below this ends a life, as in the supervisor.
const despair = -0.7

pub opaque type World {
  World(
    state: SoulState,
    /// 0 safe and barren, 1 safe with food, 2 dangerous and barren,
    /// 3 dangerous with food
    place: Int,
    habit: Float,
    dice: Seed,
    seed: Int,
    dead: Bool,
    /// What just happened, for the page to show: "", "hurt", "kind", "moved"
    event: String,
    /// What she already knew about each place when this life began
    inherited: List(safety.Place),
  )
}

/// What the page can see.
pub type View {
  View(
    place: Int,
    pleasure: Float,
    arousal: Float,
    dominance: Float,
    satiety: Float,
    energy: Float,
    rest: Float,
    /// Grows while a need is unmet. Above 0.7, with `wellbeing` under 0.3, the
    /// body gives out
    stress: Float,
    wellbeing: Float,
    /// Running average of her pleasure, which she compares her mood with
    habit: Float,
    /// Chance that she leaves this place in the next second, if nobody keeps her
    leaving: Float,
    /// "awake", "foraging" or "sleeping"
    activity: String,
    event: String,
    dead: Bool,
    /// "", "despair", "body" or "age"
    cause: String,
    life: Int,
    /// Simulated seconds lived in this life
    age: Float,
    /// Memories she carries, from this life and the last ones
    memories: Int,
    /// Blows she took in this place during this life
    harms_here: Int,
    /// Blows she took in this place in the lives before
    harms_before: Int,
    /// Simulated seconds spent here, in this life and the ones before
    lived_here: Float,
    /// Simulated seconds spent here since the last blow here
    calm_here: Float,
    /// How much she believes that this place no longer hurts (0-1)
    trust: Float,
    /// How strongly this place reminds her of something bad (0-1), in the
    /// memory that her next step uses. Healing never makes it grow
    dread: Float,
  )
}

/// What she learned about one place, in this life and the ones before.
pub type Known {
  Known(
    place: Int,
    /// Blows she took there
    harms: Int,
    /// Simulated seconds spent there
    lived: Float,
    /// Simulated seconds spent there since the last blow there
    calm: Float,
    /// How much she believes that it no longer hurts (0-1)
    trust: Float,
  )
}

/// A first life, in the safe place that has food. A seed that is not good
/// (`viva/utils/seeds`) is brought into range.
pub fn new(seed: Int) -> World {
  let seed = seeds.bring_within(seed, seeds.last_of_soul)
  let config =
    types.VivaConfig(
      ..types.default_config("VIVA"),
      noise_sigma: noise_sigma,
      seed: seed,
    )
  settle(soul.init(1, config), 1, seed)
}

fn settle(state: SoulState, place: Int, seed: Int) -> World {
  let state = without_narrative(state)
  World(
    state: move_to(state, place),
    place: place,
    habit: pleasure(state),
    dice: random.from_int(seed + 500),
    seed: seed,
    dead: False,
    event: "",
    inherited: state.safety.places,
  )
}

/// The narrative does not feed back into mood and is the costliest part of a
/// step, so it is off here, as in the experiments.
fn without_narrative(state: SoulState) -> SoulState {
  let empty =
    narrative.new_with_config(narrative.NarrativeConfig(
      max_links: 0,
      min_strength: 0.1,
      decay_rate: 0.001,
      reinforce_rate: 0.2,
    ))
  soul.SoulState(
    ..state,
    narrative: empty,
    inner_life: inner_life.InnerLife(..state.inner_life, narrative: empty),
  )
}

/// Live one simulated second. `stay` keeps her from leaving, and `calm` stops
/// the blows in the dangerous places. Nobody tells her about either.
pub fn second(world: World, stay: Bool, calm: Bool) -> World {
  case world.dead {
    True -> world
    False -> World(..world, event: "") |> wander(stay) |> happen(calm) |> live
  }
}

fn live(world: World) -> World {
  let state = steps(world.state, hz)
  let mood = pleasure(state)
  World(
    ..world,
    state: state,
    habit: world.habit +. { mood -. world.habit } /. habit_time,
    dead: cause(state) != "",
  )
}

fn steps(state: SoulState, left: Int) -> SoulState {
  case left {
    0 -> state
    _ -> steps(soul.advance(state, soul.Step(dt)), left - 1)
  }
}

fn wander(world: World, stay: Bool) -> World {
  let #(leave, dice) = random.uniform(world.dice)
  let #(where, dice) = random.uniform(dice)
  let world = World(..world, dice: dice)
  case leave <. leave_chance(world) && !stay {
    False -> world
    True -> carry(world, { world.place + 1 + float.truncate(where *. 3.0) } % 4)
  }
}

/// The worse she feels next to her recent average, the likelier she leaves.
fn leave_chance(world: World) -> Float {
  let gap = world.habit -. pleasure(world.state)
  max_leave_chance /. { 1.0 +. float.exponential(0.0 -. mood_sharpness *. gap) }
}

fn happen(world: World, calm: Bool) -> World {
  let #(event, dice) = random.uniform(world.dice)
  let #(kind, dice) = random.uniform(dice)
  let world = World(..world, dice: dice)
  case event <. event_chance, world.place >= 2 {
    False, _ -> world
    True, True if calm -> world
    True, True -> {
      let felt = case kind <. 0.5 {
        True -> stimulus.Threat
        False -> stimulus.Rejection
      }
      let state = soul.advance(world.state, soul.Stimulate(felt, 0.8))
      let body = embodiment.apply_stimulus(state.body, embodiment.Pain(0.1))
      World(..world, state: soul.SoulState(..state, body: body), event: "hurt")
    }
    True, False -> {
      let felt = case kind <. 0.5 {
        True -> stimulus.Companionship
        False -> stimulus.Safety
      }
      World(
        ..world,
        state: soul.advance(world.state, soul.Stimulate(felt, 0.8)),
        event: "kind",
      )
    }
  }
}

/// Every place there is.
const all_places = [0, 1, 2, 3]

/// Take her somewhere else. Nothing happens if there is no such place.
pub fn carry(world: World, place: Int) -> World {
  case world.dead || place == world.place || !list.contains(all_places, place) {
    True -> world
    False ->
      World(
        ..world,
        state: move_to(world.state, place),
        place: place,
        event: "moved",
      )
  }
}

/// Each place has its own mark, which is how she tells them apart.
fn mark(place: Int) -> Glyph {
  let token = place * 60 + 10
  glyph.new([token, token, token, token])
}

fn move_to(state: SoulState, place: Int) -> SoulState {
  let food = int.to_float(place % 2)
  let state = soul.advance(state, soul.Enter(mark(place)))
  soul.SoulState(
    ..state,
    body: embodiment.apply_stimulus(state.body, embodiment.FoodSupply(food)),
  )
}

/// Give her an apple.
pub fn feed(world: World) -> World {
  case world.dead {
    True -> world
    False -> {
      let body =
        embodiment.apply_stimulus(world.state.body, embodiment.Feed(0.3))
      World(..world, state: soul.SoulState(..world.state, body: body))
    }
  }
}

/// A moment of company: the same kindness that happens to her by chance in the
/// safe places.
pub fn comfort(world: World) -> World {
  case world.dead {
    True -> world
    False ->
      World(
        ..world,
        state: soul.advance(
          world.state,
          soul.Stimulate(stimulus.Companionship, 0.8),
        ),
        event: "kind",
      )
  }
}

/// A fright: what a storm makes her feel, without the pain.
pub fn scare(world: World) -> World {
  case world.dead {
    True -> world
    False -> {
      let state =
        soul.advance(world.state, soul.Stimulate(stimulus.Threat, 0.8))
      World(..world, state: state, event: "hurt", dead: cause(state) != "")
    }
  }
}

/// The blow of the trauma experiment.
pub fn hurt(world: World) -> World {
  case world.dead {
    True -> world
    False -> {
      let state =
        soul.advance(world.state, soul.Stimulate(stimulus.NearDeath, 0.8))
      World(..world, state: state, event: "hurt", dead: cause(state) != "")
    }
  }
}

/// Her next life: the strongest memories and what she learned about each place.
pub fn next_life(world: World) -> World {
  let state = world.state
  let seed = world.seed + 1_000_000
  let config =
    types.config_from_seed(
      state.name,
      state.life_number + 1,
      0.5,
      0.0,
      [state.current_glyph],
      [],
    )
  let config =
    soul.heir(
      state,
      types.VivaConfig(..config, noise_sigma: noise_sigma, seed: seed),
    )
  settle(soul.init(state.id, config), 1, seed)
}

/// Why this life ended, with the supervisor's rules, or nothing.
fn cause(state: SoulState) -> String {
  case
    pleasure(state) <. despair,
    embodiment.is_suffering(state.body),
    state.age >. state.lifespan
  {
    True, _, _ -> "despair"
    _, True, _ -> "body"
    _, _, True -> "age"
    _, _, _ -> ""
  }
}

fn pleasure(state: SoulState) -> Float {
  viva_emotion.get_pad(state.emotional).pleasure
}

/// Read the world without changing it.
pub fn look(world: World) -> View {
  let state = world.state
  let pad = viva_emotion.get_pad(state.emotional)
  let #(harms, before, lived, calm) = case state.safety.places {
    [here, ..] -> {
      let before =
        list.find(world.inherited, fn(p) {
          glyph.equals(p.context, here.context)
        })
        |> result.map(fn(p) { p.harms })
        |> result.unwrap(0)
      #(
        here.harms,
        before,
        here.exposure,
        here.exposure -. here.exposure_at_harm,
      )
    }
    [] -> #(0, 0, 0.0, 0.0)
  }
  let trust = safety.trust(state.safety)
  View(
    place: world.place,
    pleasure: pad.pleasure,
    arousal: pad.arousal,
    dominance: pad.dominance,
    satiety: state.body.satiety,
    energy: state.body.energy,
    rest: state.body.rest,
    stress: state.body.stress,
    wellbeing: embodiment.wellbeing(state.body),
    habit: world.habit,
    leaving: case world.dead {
      True -> 0.0
      False -> leave_chance(world)
    },
    activity: case state.body.activity {
      embodiment.Awake -> "awake"
      embodiment.Foraging -> "foraging"
      embodiment.Sleeping -> "sleeping"
    },
    event: world.event,
    dead: world.dead,
    cause: cause(state),
    life: state.life_number,
    age: state.age,
    memories: list.length(state.karma_bank.memories),
    harms_here: harms - before,
    harms_before: before,
    lived_here: lived,
    calm_here: calm,
    trust: trust,
    dread: soul.dread(state, dt),
  )
}

/// Read what she knows about every place she has been to, not only the one
/// where she is.
pub fn places(world: World) -> List(Known) {
  use known <- list.filter_map(world.state.safety.places)
  use place <- result.map(
    list.find(all_places, fn(place) { glyph.equals(known.context, mark(place)) }),
  )
  Known(
    place: place,
    harms: known.harms,
    lived: known.exposure,
    calm: known.exposure -. known.exposure_at_harm,
    trust: safety.trust(safety.Safety([known])),
  )
}
