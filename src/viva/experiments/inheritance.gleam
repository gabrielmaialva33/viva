//// What in an inherited past helps the next life? Five arms that differ only
//// in the `Past` a soul is reborn with.
////
//// Every arm of a seed continues from the same first life, with the same
//// draws in the world and the same noise for each soul and life. What a draw
//// does depends on where the soul is. Each death goes through the bardo and
//// the Creator, in the order of the supervisor.
////
//// - `empty`: nothing.
//// - `own`: her strongest memories and what she learned about each place.
//// - `other`: the same, from another soul of the seed.
//// - `shuffled`: her own, with the contexts permuted among the memories. The
////   mix of emotions stays, the link between emotion and place does not.
//// - `places`: what she learned about each place, without memories.
////
//// The past is taken once, at the end of the first life, and handed over
//// again at every later death. Otherwise a soul in `other` could get its own
//// memories back, and a finished life would be compared with one still being
//// lived. So a second death loses what the second life taught, in every arm;
//// production does not do that.
////
//// All souls have the same nature here. If `own` and `other` turn out equal,
//// what is inherited is knowledge of the world. It says nothing about souls
//// that differ from each other.

import gleam/bool
import gleam/dict
import gleam/float
import gleam/int
import gleam/io
import gleam/list
import gleam/result
import gleam/string
import viva/experiments/equivalence
import viva/experiments/module_ablation.{type Plan, type Run, Plan, Run} as protocol
import viva/lifecycle/bardo
import viva/lifecycle/creator.{type Creator}
import viva/memory/memory
import viva/soul/soul.{type SoulState}
import viva/types.{type Past, Past}
import viva/utils/range
import viva_glyph/glyph
import viva_math/random

/// What a soul is reborn with.
pub type Arm {
  Empty
  Own
  Other
  Shuffled
  Places
}

/// Whether safe and hostile places trade roles at rebirth, and the arm.
pub type Condition {
  Condition(swapped: Bool, arm: Arm)
}

/// The five arms, in the order of the report.
pub const arms = [Empty, Own, Other, Shuffled, Places]

/// Treated arm and its reference. The last three separate what `own` adds:
/// the emotions alone, their link to a place, and both.
const contrasts = [
  #(Own, Empty),
  #(Other, Empty),
  #(Shuffled, Empty),
  #(Places, Empty),
  #(Other, Own),
  #(Shuffled, Places),
  #(Own, Shuffled),
  #(Own, Places),
]

/// The outcome of the equivalence test between `other` and `own`.
pub const primary = "early_hostile_share"

/// Souls start in place `id % 4`. The donor is four souls ahead in a group of
/// eight, so it was born in the same place as its heir.
const souls = 8

const donor_distance = 4

/// Added to the seed of a soul. Noise uses 0 and the world uses 500.
const shuffle_stream = 700

/// The experiment at full size, except for the seeds and the length.
pub fn plan(first_seed: Int, seeds: Int, seconds: Int) -> Plan {
  Plan(
    first_seed: first_seed,
    seeds: seeds,
    field_seconds: seconds,
    souls: souls,
    danger_ends: False,
    harm_chance: 0.05,
  )
}

/// Name of an arm in the CSV.
pub fn name(arm: Arm) -> String {
  case arm {
    Empty -> "empty"
    Own -> "own"
    Other -> "other"
    Shuffled -> "shuffled"
    Places -> "places"
  }
}

// =============================================================================
// ARMS
// =============================================================================

/// The past each soul of a group is reborn with, in the order of the group.
@internal
pub fn bequests(group: List(SoulState), arm: Arm, seed: Int) -> List(Past) {
  case arm {
    Empty -> list.map(group, fn(_) { types.no_past })
    Own -> list.map(group, own_past)
    Other ->
      list.append(
        list.drop(group, donor_distance),
        list.take(group, donor_distance),
      )
      |> list.map(own_past)
    Shuffled ->
      list.map(group, fn(state) {
        shuffle(own_past(state), seed * 1000 + shuffle_stream + state.id)
      })
    Places ->
      list.map(group, fn(state) { Past(..own_past(state), memories: []) })
  }
}

/// What `soul.heir` hands over by default.
fn own_past(state: SoulState) -> Past {
  Past(
    memories: memory.legacy(state.karma_bank, types.default_legacy),
    places: state.safety.places,
  )
}

/// Permute the contexts with a stream of their own, so the draws of the world
/// and of the noise stay the ones of the other arms.
fn shuffle(past: Past, stream: Int) -> Past {
  let #(contexts, _) =
    past.memories
    |> list.map(fn(m) { m.context_glyph })
    |> random.shuffle(random.from_int(stream), _)
  let memories =
    list.map2(past.memories, contexts, fn(m, context) {
      memory.GlyphMemory(..m, context_glyph: context)
    })
  Past(..past, memories: memories)
}

/// Death, bardo, Creator and rebirth, as in the supervisor. Only the past is
/// chosen by the arm. A soul that is fully liberated does not come back.
@internal
pub fn passage(
  creator: Creator,
  state: SoulState,
  past: Past,
  seed: Int,
) -> #(Creator, Result(SoulState, Nil)) {
  let final = soul.death_state(state)
  let bank = final.karma_bank
  let #(outcome, _) = bardo.run_bardo_cycle(final.current_glyph, bank)
  let liberated = case outcome {
    bardo.FullLiberation(..) -> True
    bardo.BodhisattvaPath(..) | bardo.ContinuedSamsara(..) -> False
  }
  let creator =
    creator.process_death(
      creator,
      final.id,
      bardo.get_seed_glyphs(outcome),
      bank.total_karma,
      liberated,
    )
  use <- bool.guard(liberated, #(creator, Error(Nil)))
  let #(creator, life) =
    creator.begin_life(creator, final.id, final.life_number + 1)
  let config =
    types.config_from_seed(
      final.name,
      life.life_number,
      life.initial_mood,
      life.initial_karma,
      life.inherited_glyphs,
      life.relevant_archetypes,
    )
  let config = types.VivaConfig(..soul.heir(final, config), past: past)
  #(creator, Ok(protocol.awaken_next(final, config, seed, protocol.healed)))
}

// =============================================================================
// EXPERIMENT
// =============================================================================

/// Every arm in the world she knew, then in the swapped one.
pub fn conditions() -> List(Condition) {
  use swapped <- list.flat_map([False, True])
  use arm <- list.map(arms)
  Condition(swapped, arm)
}

/// One seed: a first life, then a second one in every condition.
@internal
pub fn run(plan: Plan, seed: Int) -> List(#(Condition, Run)) {
  let first_life = protocol.first_life(plan, seed)
  use condition <- list.map(conditions())
  let after = second_life(plan, first_life, condition, seed)
  let group = list.map(first_life, fn(d) { d.state })
  let metrics =
    list.flatten([
      protocol.afterlife_metrics(after),
      [
        #("early_deaths", int.to_float(after.early_deaths)),
        #("liberated", int.to_float(list.length(after.gone))),
      ],
      inherited(group, condition.arm, seed),
    ])
  #(condition, Run(seed, protocol.healed, metrics))
}

@internal
pub fn second_life(
  plan: Plan,
  first_life: List(protocol.Dweller),
  condition: Condition,
  seed: Int,
) -> protocol.Afterlife(Creator) {
  let group = list.map(first_life, fn(d) { d.state })
  let pasts =
    list.map2(group, bequests(group, condition.arm, seed), fn(state, past) {
      #(state.id, past)
    })
    |> dict.from_list
  let creator =
    list.fold(group, creator.new(), fn(creator, state) {
      creator.begin_life(creator, state.id, state.life_number).0
    })
  use creator, state <- protocol.afterlife(
    plan,
    first_life,
    protocol.healed,
    condition.swapped,
    creator,
  )
  let past = dict.get(pasts, state.id) |> result.unwrap(types.no_past)
  passage(creator, state, past, seed)
}

/// Whether the arm did what it says: memories per soul and, after a shuffle,
/// the share of them that now belongs to another place.
fn inherited(
  group: List(SoulState),
  arm: Arm,
  seed: Int,
) -> List(#(String, Float)) {
  let memories = fn(arm) {
    list.flat_map(bequests(group, arm, seed), fn(past) { past.memories })
  }
  let given = memories(arm)
  let count = int.to_float(list.length(given))
  let carried = #(
    "inherited_memories",
    count /. int.to_float(list.length(group)),
  )
  case arm {
    Shuffled if count >. 0.0 -> {
      let moved =
        list.zip(memories(Own), given)
        |> list.count(fn(pair) {
          !glyph.equals({ pair.0 }.context_glyph, { pair.1 }.context_glyph)
        })
      [carried, #("moved_memories", int.to_float(moved) /. count)]
    }
    _ -> [carried]
  }
}

/// What to print once every seed has run.
pub type Report {
  /// Means of the arms and differences between them
  Summary
  /// The same, then `other` against `own` with a margin fixed beforehand
  Equivalence(margin: Float)
  /// Every value of every seed
  PerSeed
}

/// Run every seed, each in its own process.
pub fn simulate(plan: Plan) -> List(#(Condition, Run)) {
  range.range_inclusive(plan.first_seed, plan.first_seed + plan.seeds - 1)
  |> protocol.in_parallel(run(plan, _))
  |> list.flatten
}

/// Print the CSV of the results, from any engine.
pub fn print(results: List(#(Condition, Run)), report: Report) -> Nil {
  let lines = case report {
    Summary -> rows(results)
    Equivalence(margin) ->
      list.append(rows(results), equivalence_rows(results, margin))
    PerSeed -> seed_rows(results)
  }
  list.each(lines, io.println)
}

fn runs_of(
  results: List(#(Condition, Run)),
  condition: Condition,
) -> List(Run) {
  list.filter_map(results, fn(r) {
    case r.0 == condition {
      True -> Ok(r.1)
      False -> Error(Nil)
    }
  })
}

/// Name of a world in the CSV.
@internal
pub fn world(swapped: Bool) -> String {
  case swapped {
    True -> "swapped"
    False -> "same"
  }
}

/// Means of every arm, then paired differences between arms.
@internal
pub fn rows(results: List(#(Condition, Run))) -> List(String) {
  let rows = {
    use swapped <- list.flat_map([False, True])
    let of = fn(arm) { runs_of(results, Condition(swapped, arm)) }
    let means = {
      use arm <- list.flat_map(arms)
      use m <- list.map(protocol.summary(of(arm)))
      protocol.row([world(swapped), name(arm), m.0], m.1, m.2)
    }
    let effects = {
      use #(arm, reference) <- list.flat_map(contrasts)
      let label = name(arm) <> "-" <> name(reference)
      // What only one of the arms has cannot be compared.
      let shared = list.map(protocol.summary(of(arm)), fn(m) { m.0 })
      use m <- list.map(
        protocol.paired(of(arm), of(reference))
        |> list.filter(fn(m) { list.contains(shared, m.0) }),
      )
      protocol.row([world(swapped), label, m.0], m.1, m.2)
    }
    list.append(means, effects)
  }
  ["world,arm,metric,mean,standard_error", ..rows]
}

/// Every value of every seed, unrounded, to choose a margin from a pilot or to
/// check the statistics with another program.
@internal
pub fn seed_rows(results: List(#(Condition, Run))) -> List(String) {
  let rows = {
    use #(condition, run) <- list.flat_map(results)
    use #(metric, value) <- list.map(run.metrics)
    [
      int.to_string(run.seed),
      world(condition.swapped),
      name(condition.arm),
      metric,
      float.to_string(value),
    ]
    |> string.join(",")
  }
  ["seed,world,arm,metric,value", ..rows]
}

/// `other` minus `own` against a margin, once per world. Two arms that both do
/// nothing are also equal, so read it next to `own-empty`.
@internal
pub fn equivalence_rows(
  results: List(#(Condition, Run)),
  margin: Float,
) -> List(String) {
  let rows = {
    use swapped <- list.map([False, True])
    let of = fn(arm) { runs_of(results, Condition(swapped, arm)) }
    let verdict = case differences(of(Other), of(Own), primary) {
      Error(_) -> ["", "", "", "", "", "", "missing-seed"]
      Ok(values) ->
        case equivalence.paired_tost(values, margin) {
          Ok(e) -> [
            int.to_string(e.seeds),
            float.to_string(e.mean),
            float.to_string(e.error),
            float.to_string(e.low),
            float.to_string(e.high),
            float.to_string(e.p_value),
            case e.equivalent {
              True -> "equivalent"
              False -> "not-shown"
            },
          ]
          Error(why) -> [
            int.to_string(list.length(values)),
            "",
            "",
            "",
            "",
            "",
            case why {
              equivalence.InvalidMargin -> "invalid-margin"
              equivalence.TooFewSeeds -> "too-few-seeds"
              equivalence.NoVariance -> "no-variance"
            },
          ]
        }
    }
    string.join(
      [world(swapped), "other-own", primary, float.to_string(margin), ..verdict],
      ",",
    )
  }
  [
    "world,equivalence,metric,margin,seeds,mean,standard_error,low_90,high_90,p_value,verdict",
    ..rows
  ]
}

/// One difference per seed. An error if a seed lacks its pair, because
/// dropping it in silence would change the sample.
@internal
pub fn differences(
  treated: List(Run),
  reference: List(Run),
  metric: String,
) -> Result(List(Float), Nil) {
  use <- bool.guard(list.length(treated) != list.length(reference), Error(Nil))
  use r <- list.try_map(reference)
  use t <- result.try(list.find(treated, fn(t) { t.seed == r.seed }))
  use after <- result.try(list.key_find(t.metrics, metric))
  use before <- result.map(list.key_find(r.metrics, metric))
  after -. before
}
