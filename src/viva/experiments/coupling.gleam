//// Do souls in similar moods change each other? Four arms that differ only in
//// who hears whom, with the same draws in the world and the same noise.
////
//// - `off`: nobody hears anybody.
//// - `exact`: the rule of the coordinator. Two glyphs must share at least two
////   of their four tokens.
//// - `graded`: the closer two moods are, the more they pull each other. The
////   event and the way a soul feels it are those of `exact`.
//// - `shuffled`: the graded rule, but each soul hears the souls of another
////   seed, which hear each other and never her. She gets company with the same
////   kind of moods, so what `graded` adds to it needs the real partner.
////
//// Listening is not enough to say that a soul changed another. So each arm
//// also runs a twin world where only one soul is hurt, and the outcome is what
//// changes in the others. Without a causal path it is exactly zero, as in
//// `off` and `shuffled`.
////
//// Two protocols, both from `module_ablation`: the field, where mood decides
//// when to leave a place, and the trauma, where nothing else happens.

import gleam/bool
import gleam/float
import gleam/int
import gleam/io
import gleam/list
import gleam/option.{type Option, None, Some}
import gleam/result
import gleam/string
import viva/experiments/module_ablation.{
  type Dweller, type Plan, type Run, Plan, Run,
} as protocol
import viva/infra/supervisor
import viva/memory/memory
import viva/soul/pad_glyph
import viva/soul/resonance.{type Ledger, type Rule}
import viva/soul/soul.{type SoulState}
import viva/utils/range
import viva_emotion/pad
import viva_emotion/stimulus

/// Who a soul resonates with.
pub type Arm {
  Off
  Exact
  Graded
  Shuffled
}

/// The four arms, in the order of the report.
pub const arms = [Off, Exact, Graded, Shuffled]

/// Treated arm and its reference.
const contrasts = [
  #(Exact, Off),
  #(Graded, Off),
  #(Shuffled, Off),
  #(Graded, Exact),
  #(Graded, Shuffled),
]

/// Moods this far apart no longer pull each other. The PAD cube has a diagonal
/// of 3.46.
pub const default_reach = 1.0

/// At 1 an event of full intensity moves its target 5% of the way every tick,
/// as under the exact rule. The graded rule fires at almost every tick, so
/// seven partners would then pull 35 times harder than a soul returns to her
/// own temperament. Here the two pulls are about equal.
pub const default_gain = 0.03

/// Added to a seed to get the group that `shuffled` listens to.
const strangers_apart = 2_000_000

/// When the first of three blows lands in the twin field, in seconds.
const blow_at = 600

/// The first part of what follows a blow, in seconds.
const at_once = 60

/// Contagion below this is over, in units of pleasure.
const faint = 0.01

/// The experiment at full size, except for the seeds and the length.
pub fn plan(first_seed: Int, seeds: Int, seconds: Int) -> Plan {
  Plan(
    first_seed: first_seed,
    seeds: seeds,
    field_seconds: seconds,
    souls: 8,
    danger_ends: False,
    harm_chance: 0.05,
  )
}

/// Shortest field that leaves time to see what a blow does.
pub const shortest = 900

/// Name of an arm in the CSV.
pub fn name(arm: Arm) -> String {
  case arm {
    Off -> "off"
    Exact -> "exact"
    Graded -> "graded"
    Shuffled -> "shuffled"
  }
}

// =============================================================================
// COUPLING
// =============================================================================

/// The souls under study, the ones they hear when these are strangers, and
/// what resonance did to the first.
@internal
pub type Company {
  Company(souls: List(SoulState), strangers: List(SoulState), ledger: Ledger)
}

/// One production tick: everyone steps, then resonates.
@internal
pub fn tick(company: Company, arm: Arm, graded: Rule, now: Int) -> Company {
  let step = list.map(_, soul.advance(_, soul.Step(protocol.dt)))
  let souls = step(company.souls)
  let among = fn(rule) {
    let #(souls, ledger) = hear(souls, souls, rule, now, company.ledger)
    Company(..company, souls:, ledger:)
  }
  case arm {
    Off -> Company(..company, souls: souls)
    Exact -> among(resonance.ExactGlyph)
    Graded -> among(graded)
    Shuffled -> {
      let strangers = step(company.strangers)
      let #(souls, ledger) = hear(souls, strangers, graded, now, company.ledger)
      let #(strangers, _) =
        hear(strangers, strangers, graded, now, resonance.new_ledger())
      Company(souls:, strangers:, ledger:)
    }
  }
}

/// Every listener feels every speaker that has another number.
fn hear(
  listeners: List(SoulState),
  speakers: List(SoulState),
  rule: Rule,
  now: Int,
  ledger: Ledger,
) -> #(List(SoulState), Ledger) {
  let view = list.map(_, fn(s) { supervisor.resonance_view(soul.snapshot(s)) })
  let #(_, events) =
    resonance.exchange(view(speakers), view(listeners), now, rule)
  let #(shift, listeners) = {
    use shift, listener <- list.map_fold(listeners, 0.0)
    use #(shift, listener), event <- list.fold(events, #(shift, listener))
    use <- bool.guard(event.target != listener.id, #(shift, listener))
    let moved = soul.resonate(listener, event)
    #(shift +. distance(listener, moved), moved)
  }
  let possible = list.length(partners(listeners, speakers))
  #(listeners, resonance.record(ledger, events, possible:, shift:))
}

fn partners(
  listeners: List(SoulState),
  speakers: List(SoulState),
) -> List(#(SoulState, SoulState)) {
  use listener <- list.flat_map(listeners)
  use speaker <- list.filter_map(speakers)
  case listener.id == speaker.id {
    True -> Error(Nil)
    False -> Ok(#(listener, speaker))
  }
}

fn distance(a: SoulState, b: SoulState) -> Float {
  pad.distance(a.emotional.pad, b.emotional.pad)
}

fn second(company: Company, arm: Arm, graded: Rule, now: Int) -> Company {
  use company, i <- list.fold(
    range.range_inclusive(0, protocol.hz - 1),
    company,
  )
  tick(company, arm, graded, now * protocol.hz + i)
}

fn ledger_metrics(
  ledger: Ledger,
  soul_seconds: Float,
) -> List(#(String, Float)) {
  let events = int.to_float(ledger.events)
  let rate = protocol.ratio(events, int.to_float(ledger.possible))
  let when_heard = case ledger.events > 0 {
    False -> []
    True -> [
      #("resonance_intensity", ledger.intensity /. events),
      #("resonance_shift", ledger.shift /. events),
      #(
        "resonance_seconds",
        events *. protocol.dt /. int.to_float(ledger.episodes),
      ),
    ]
  }
  [
    #("resonance_rate", rate),
    #("influence", protocol.ratio(ledger.shift *. 60.0, soul_seconds)),
    ..when_heard
  ]
}

// =============================================================================
// FIELD
// =============================================================================

/// One soul at the end of one second.
@internal
pub type Moment {
  Moment(id: Int, place: Int, mood: Float, hostile: Bool, dead: Bool)
}

/// A finished field and everything that was seen in it.
@internal
pub type Field {
  Field(
    dwellers: List(Dweller),
    strangers: List(Dweller),
    ledger: Ledger,
    /// One list per second, the first second first
    moments: List(List(Moment)),
    /// Mean distance of each second between a soul and those she can hear
    distances: List(Float),
    /// Who is struck, or would be: the first soul alive at `blow_at`
    victim: Option(Int),
  )
}

/// Run a field. `hurt` strikes the victim three times from `blow_at` on, for
/// as long as she lives. The strangers are never struck.
@internal
pub fn field(
  plan: Plan,
  seed: Int,
  arm: Arm,
  graded: Rule,
  hurt: Bool,
) -> Field {
  let settlers = protocol.settlers(plan, _, protocol.healed)
  let strangers = case arm {
    Shuffled -> settlers(seed + strangers_apart)
    Off | Exact | Graded -> []
  }
  let start =
    Field(settlers(seed), strangers, resonance.new_ledger(), [], [], None)
  let end = {
    use field, now <- list.fold(
      range.range_inclusive(1, plan.field_seconds),
      start,
    )
    let act = protocol.act(_, protocol.healed, now, plan)
    let dwellers = act(field.dwellers)
    let victim = case now == blow_at {
      True ->
        list.first(protocol.living(dwellers))
        |> result.map(fn(state) { state.id })
        |> option.from_result
      False -> field.victim
    }
    let dwellers = case hurt && is_blow(now) {
      True -> list.map(dwellers, strike(_, victim))
      False -> dwellers
    }
    let strangers = act(field.strangers)
    let company =
      Company(
        protocol.living(dwellers),
        protocol.living(strangers),
        field.ledger,
      )
      |> second(arm, graded, now)
    let heard = case arm {
      Shuffled -> company.strangers
      Off | Exact | Graded -> company.souls
    }
    let dwellers = protocol.witness(dwellers, company.souls, now, plan)
    Field(
      dwellers: dwellers,
      strangers: protocol.witness(strangers, company.strangers, now, plan),
      ledger: company.ledger,
      moments: [list.map(dwellers, moment), ..field.moments],
      distances: case partners(company.souls, heard) {
        [] -> field.distances
        pairs -> [
          mean(list.map(pairs, fn(pair) { distance(pair.0, pair.1) })),
          ..field.distances
        ]
      },
      victim: victim,
    )
  }
  Field(..end, moments: list.reverse(end.moments))
}

fn is_blow(now: Int) -> Bool {
  now == blow_at || now == blow_at + 2 || now == blow_at + 4
}

/// A threat, not a near death: that one kills by despair and what the others
/// would miss is her company.
fn strike(d: Dweller, victim: Option(Int)) -> Dweller {
  case Some(d.state.id) == victim && !d.dead {
    False -> d
    True ->
      protocol.Dweller(
        ..d,
        state: soul.advance(d.state, soul.Stimulate(stimulus.Threat, 0.8)),
      )
  }
}

fn moment(d: Dweller) -> Moment {
  Moment(
    id: d.state.id,
    place: d.place,
    mood: protocol.pleasure(d.state),
    hostile: protocol.is_hostile(d),
    dead: d.dead,
  )
}

/// What each arm lives when nobody is struck.
fn calm_metrics(plan: Plan, field: Field) -> List(#(String, Float)) {
  let lived =
    int.to_float(int.sum(list.map(field.dwellers, fn(d) { d.alive_for })))
  list.flatten([
    ledger_metrics(field.ledger, lived),
    [
      #("partner_distance", mean(field.distances)),
      #("mood_sd", mood_deviation(field.moments)),
      #("moves_per_hour", protocol.ratio(moves(field.moments) *. 3600.0, lived)),
    ],
    protocol.field_metrics(plan, field.dwellers),
    memory_metrics(field.dwellers),
  ])
}

/// How much the mood of a soul varies along her life, on average.
fn mood_deviation(moments: List(List(Moment))) -> Float {
  let moments = list.flatten(moments) |> list.filter(fn(m) { !m.dead })
  let ids = list.unique(list.map(moments, fn(m) { m.id }))
  mean({
    use id <- list.map(ids)
    let moods =
      list.filter(moments, fn(m) { m.id == id }) |> list.map(fn(m) { m.mood })
    let centre = mean(moods)
    list.map(moods, fn(m) { { m -. centre } *. { m -. centre } })
    |> mean
    |> float.square_root
    |> result.unwrap(0.0)
  })
}

fn moves(moments: List(List(Moment))) -> Float {
  list.window_by_2(moments)
  |> list.flat_map(fn(pair) { list.zip(pair.0, pair.1) })
  |> list.count(fn(pair) { { pair.0 }.place != { pair.1 }.place })
  |> int.to_float
}

/// What the souls keep of their lives. Resonance never writes a memory by
/// itself, but a memory records the mood that it helped to make.
fn memory_metrics(dwellers: List(Dweller)) -> List(#(String, Float)) {
  let banks = list.map(dwellers, fn(d) { d.state.karma_bank })
  let kept = list.flat_map(banks, fn(bank) { bank.memories })
  let count = int.to_float(list.length(kept))
  [
    #("memories", protocol.ratio(count, int.to_float(list.length(banks)))),
    #("memory_mood", remembered(dwellers)),
    #("place_contrast", mean(list.map(dwellers, place_contrast))),
  ]
}

/// Mean pleasure recorded in the memories of a group.
fn remembered(dwellers: List(Dweller)) -> Float {
  dwellers
  |> list.flat_map(fn(d) { d.state.karma_bank.memories })
  |> list.map(fn(m) { pad_glyph.decode(m.glyph).pleasure })
  |> mean
}

/// Evoked pleasure in the safe places minus the hostile ones: how well her
/// memories tell where it hurts. A place never lived in evokes nothing.
fn place_contrast(d: Dweller) -> Float {
  let evoked = fn(place) {
    let context = protocol.place_glyph(place)
    case memory.recollect(d.state.karma_bank, context) {
      Some(r) -> r.feeling.pleasure *. r.confidence
      None -> 0.0
    }
  }
  { evoked(0) +. evoked(1) -. evoked(2) -. evoked(3) } /. 2.0
}

/// What changes when one soul is struck, in her and in the others. Every value
/// is the struck world minus the spared one.
@internal
pub fn blow_metrics(spared: Field, struck: Field) -> List(#(String, Float)) {
  // Both worlds are the same until the blow, so they have the same victim.
  let is_victim = fn(id) { Some(id) == spared.victim }
  let own = fn(m: Moment) { is_victim(m.id) }
  let others = fn(m: Moment) { !is_victim(m.id) }
  let from_blow = fn(field: Field) { list.drop(field.moments, blow_at - 1) }
  let before = from_blow(spared)
  let after = from_blow(struck)
  let change = fn(measure: fn(List(List(Moment))) -> Float) {
    measure(after) -. measure(before)
  }
  let company = fn(field: Field) {
    list.filter(field.dwellers, fn(d) { !is_victim(d.state.id) })
  }
  let harms = fn(field) { int.sum(list.map(company(field), fn(d) { d.harms })) }
  let deaths = fn(field) { list.count(company(field), fn(d) { d.dead }) }
  let first = list.take(_, at_once)
  [
    #("own_mood_at_once", change(fn(m) { mood_of(first(m), own) })),
    #("own_hostile_change", change(hostile_of(_, own))),
    #("others_mood_at_once", change(fn(m) { mood_of(first(m), others) })),
    #("others_mood_change", change(mood_of(_, others))),
    #("others_elsewhere", elsewhere(before, after, others)),
    #("others_hostile_change", change(hostile_of(_, others))),
    #("others_harms_change", int.to_float(harms(struck) - harms(spared))),
    #("others_deaths_change", int.to_float(deaths(struck) - deaths(spared))),
    #(
      "others_memory_change",
      remembered(company(struck)) -. remembered(company(spared)),
    ),
  ]
}

fn mood_of(moments: List(List(Moment)), who: fn(Moment) -> Bool) -> Float {
  list.flatten(moments)
  |> list.filter(fn(m) { who(m) && !m.dead })
  |> list.map(fn(m) { m.mood })
  |> mean
}

fn hostile_of(moments: List(List(Moment)), who: fn(Moment) -> Bool) -> Float {
  let lived = list.flatten(moments) |> list.filter(fn(m) { who(m) && !m.dead })
  protocol.ratio(
    int.to_float(list.count(lived, fn(m) { m.hostile })),
    int.to_float(list.length(lived)),
  )
}

/// Share of the time, while alive in both worlds, that the others spend in a
/// place where they would not have been. It has no direction: a tiny push at
/// the right second is enough to change a whole path.
fn elsewhere(
  spared: List(List(Moment)),
  struck: List(List(Moment)),
  who: fn(Moment) -> Bool,
) -> Float {
  let pairs =
    list.zip(list.flatten(spared), list.flatten(struck))
    |> list.filter(fn(pair) {
      who(pair.0) && !{ pair.0 }.dead && !{ pair.1 }.dead
    })
  protocol.ratio(
    int.to_float(list.count(pairs, fn(p) { { p.0 }.place != { p.1 }.place })),
    int.to_float(list.length(pairs)),
  )
}

fn mean(values: List(Float)) -> Float {
  protocol.ratio(float.sum(values), int.to_float(list.length(values)))
}

// =============================================================================
// TRAUMA
// =============================================================================

/// The trauma of `module_ablation` under one arm: pleasure per second of the
/// first soul and of the others, and what resonance did after the warm-up.
@internal
pub fn trauma(
  seed: Int,
  arm: Arm,
  graded: Rule,
  hurt: Bool,
) -> #(List(#(Float, Float)), Ledger) {
  let group = protocol.trauma_group(_, protocol.healed)
  let strangers = case arm {
    Shuffled -> group(seed + strangers_apart)
    Off | Exact | Graded -> []
  }
  let start =
    list.fold(
      range.range_inclusive(1, protocol.warm_up),
      Company(group(seed), strangers, resonance.new_ledger()),
      fn(company, now) { second(company, arm, graded, now) },
    )
  let #(company, trace) = {
    use #(company, trace), now <- list.fold(
      range.range_inclusive(1, protocol.trauma_seconds),
      #(Company(..start, ledger: resonance.new_ledger()), []),
    )
    let event = fn(souls, hurt) {
      protocol.trauma_event(souls, protocol.healed, now, hurt)
    }
    let company =
      Company(
        ..company,
        souls: event(company.souls, hurt),
        strangers: event(company.strangers, False),
      )
      |> second(arm, graded, protocol.warm_up + now)
    #(company, [protocol.trauma_reading(company.souls), ..trace])
  }
  #(list.reverse(trace), company.ledger)
}

fn trauma_metrics(seed: Int, arm: Arm, graded: Rule) -> List(#(String, Float)) {
  let #(spared, _) = trauma(seed, arm, graded, False)
  let #(hurt, ledger) = trauma(seed, arm, graded, True)
  let contagion =
    list.zip(spared, hurt)
    |> list.take(1200)
    |> list.index_map(fn(pair, i) { #(i + 1, pair.0.1 -. pair.1.1) })
  list.append(protocol.trauma_metrics(spared:, hurt:), [
    #(
      "contagion_peak",
      list.fold(contagion, 0.0, fn(peak, c) { float.max(peak, c.1) }),
    ),
    #(
      "contagion_seconds",
      list.fold(contagion, 0.0, fn(last, c) {
        case float.absolute_value(c.1) >. faint {
          True -> int.to_float(c.0)
          False -> last
        }
      }),
    ),
    #(
      "trauma_resonance_rate",
      protocol.ratio(int.to_float(ledger.events), int.to_float(ledger.possible)),
    ),
  ])
}

// =============================================================================
// EXPERIMENT
// =============================================================================

/// One seed under one arm: both protocols, each with its twin.
@internal
pub fn run(plan: Plan, seed: Int, arm: Arm, graded: Rule) -> Run {
  let spared = field(plan, seed, arm, graded, False)
  let struck = field(plan, seed, arm, graded, True)
  Run(
    seed,
    protocol.healed,
    list.flatten([
      calm_metrics(plan, spared),
      blow_metrics(spared, struck),
      trauma_metrics(seed, arm, graded),
    ]),
  )
}

/// Run every arm of every seed, each in its own process.
pub fn simulate(plan: Plan, graded: Rule) -> List(#(Arm, Run)) {
  let jobs = {
    use seed <- list.flat_map(range.range_inclusive(
      plan.first_seed,
      plan.first_seed + plan.seeds - 1,
    ))
    list.map(arms, fn(arm) { #(seed, arm) })
  }
  use #(seed, arm) <- protocol.in_parallel(jobs)
  #(arm, run(plan, seed, arm, graded))
}

/// Print the CSV: means and differences, or every value of every seed.
pub fn print(results: List(#(Arm, Run)), per_seed per_seed: Bool) -> Nil {
  case per_seed {
    True -> seed_rows(results)
    False -> rows(results)
  }
  |> list.each(io.println)
}

/// Means of every arm, then paired differences between arms.
@internal
pub fn rows(results: List(#(Arm, Run))) -> List(String) {
  let of = fn(arm) {
    list.filter(results, fn(r) { r.0 == arm }) |> list.map(fn(r) { r.1 })
  }
  let means = {
    use arm <- list.flat_map(arms)
    use m <- list.map(protocol.summary(of(arm)))
    protocol.row([name(arm), m.0], m.1, m.2)
  }
  let effects = {
    use #(arm, reference) <- list.flat_map(contrasts)
    // What only one of the arms has cannot be compared.
    let shared = list.map(protocol.summary(of(arm)), fn(m) { m.0 })
    use m <- list.map(
      protocol.paired(of(arm), of(reference))
      |> list.filter(fn(m) { list.contains(shared, m.0) }),
    )
    protocol.row([name(arm) <> "-" <> name(reference), m.0], m.1, m.2)
  }
  ["arm,metric,mean,standard_error", ..list.append(means, effects)]
}

/// Every value of every seed, unrounded.
@internal
pub fn seed_rows(results: List(#(Arm, Run))) -> List(String) {
  let rows = {
    use #(arm, run) <- list.flat_map(results)
    use #(metric, value) <- list.map(run.metrics)
    [int.to_string(run.seed), name(arm), metric, float.to_string(value)]
    |> string.join(",")
  }
  ["seed,arm,metric,value", ..rows]
}
