//// Do souls in similar moods change each other? Arms that differ only in who
//// hears whom, with the same draws in the world and the same noise.
////
//// - `off`: nobody hears anybody.
//// - `exact`: the rule of the coordinator. Two glyphs must share at least two
////   of their four tokens.
//// - `graded`: the closer two moods are, the more they pull each other. The
////   event and the way a soul feels it are those of `exact`.
//// - `shuffled`: the graded rule, but each soul hears the souls of another
////   seed, which hear each other and never her. She gets company with the same
////   kind of moods, so what `graded` adds to it needs the real partner.
//// - `replay`: the graded rule, but each soul hears a recording of her own
////   partners, taken from `graded` and played 60 s late. They lived with her
////   and heard her, and cannot answer what she feels now. Only
////   `simulate_with_replay` runs it, with the readouts that the
////   preregistration in `experiments/resonance/prereg.md` added.
////
//// Listening is not enough to say that a soul changed another. So each arm
//// also runs a twin world where only one soul is hurt, and the outcome is what
//// changes in the others. Without a causal path it is exactly zero, as in
//// `off`, `shuffled` and `replay`.
////
//// Two protocols, both from `module_ablation`: the field, where mood decides
//// when to leave a place, and the trauma, where nothing else happens.

import gleam/bool
import gleam/dict.{type Dict}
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
import viva/soul/resonance.{
  type Ledger, type ResonanceEvent, type Rule, type VivaId, type VivaState,
}
import viva/soul/soul.{type SoulState}
import viva/utils/range
import viva_emotion/pad.{type Pad}
import viva_emotion/stimulus

/// Who a soul resonates with.
pub type Arm {
  Off
  Exact
  Graded
  Shuffled
  Replay
}

/// The four arms of the exploratory run, in the order of the report.
pub const arms = [Off, Exact, Graded, Shuffled]

/// The five arms of the preregistration.
pub const arms_with_replay = [Off, Exact, Graded, Shuffled, Replay]

/// Treated arm and its reference.
const contrasts = [
  #(Exact, Off),
  #(Graded, Off),
  #(Shuffled, Off),
  #(Graded, Exact),
  #(Graded, Shuffled),
  #(Graded, Replay),
  #(Replay, Shuffled),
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

/// How late the partners of `replay` are heard, in seconds.
pub const replay_delay = 60

/// The second whose end tells how far apart the wounded soul and each of the
/// others are. The third blow lands in it.
const wounded_at = 604

/// Moods closer than this are similar, whatever the reach of the rule.
const similar = 0.25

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
    Replay -> "replay"
  }
}

// =============================================================================
// COUPLING
// =============================================================================

/// One second of a recording.
@internal
pub type Take {
  Take(
    /// What the living said in each tick, the first tick first
    ticks: List(List(VivaState)),
    /// Who was alive when the second ended, after they heard each other
    end: List(VivaState),
  )
}

/// The souls under study, the ones they hear when these are strangers, what
/// is still to be heard of a recording, and what resonance did to the first.
@internal
pub type Company {
  Company(
    souls: List(SoulState),
    strangers: List(SoulState),
    /// One take per second, the next second first
    tape: List(Take),
    ledger: Ledger,
    /// The second that just ended, as a recording would keep it
    take: Take,
    /// Whose events are added up in `dose`, if anyone's
    wounded: Option(VivaId),
    /// Intensity times seconds that each soul received from the wounded one
    dose: Dict(VivaId, Float),
  )
}

/// A company that has not heard anything yet.
@internal
pub fn company(
  souls: List(SoulState),
  strangers: List(SoulState),
  tape: List(Take),
) -> Company {
  Company(
    souls:,
    strangers:,
    tape:,
    ledger: resonance.new_ledger(),
    take: Take([], []),
    wounded: None,
    dose: dict.new(),
  )
}

/// One production tick: everyone steps, then resonates. `recorded` is what
/// `replay` hears.
@internal
pub fn tick(
  company: Company,
  arm: Arm,
  graded: Rule,
  recorded: List(VivaState),
  now: Int,
) -> Company {
  let step = list.map(_, soul.advance(_, soul.Step(protocol.dt)))
  let souls = step(company.souls)
  let among = fn(rule) {
    let said = views(souls)
    let #(souls, ledger, events) = hear(souls, said, rule, now, company.ledger)
    let take = Take(..company.take, ticks: [said, ..company.take.ticks])
    let dose = list.fold(events, company.dose, add_dose(company.wounded))
    Company(..company, souls:, ledger:, take:, dose:)
  }
  case arm {
    Off -> Company(..company, souls: souls)
    Exact -> among(resonance.ExactGlyph)
    Graded -> among(graded)
    Shuffled -> {
      let strangers = step(company.strangers)
      let said = views(strangers)
      let #(souls, ledger, _) = hear(souls, said, graded, now, company.ledger)
      let #(strangers, _, _) =
        hear(strangers, said, graded, now, resonance.new_ledger())
      Company(..company, souls:, strangers:, ledger:)
    }
    Replay -> {
      let #(souls, ledger, _) =
        hear(souls, recorded, graded, now, company.ledger)
      Company(..company, souls:, ledger:)
    }
  }
}

fn views(souls: List(SoulState)) -> List(VivaState) {
  list.map(souls, fn(s) { supervisor.resonance_view(soul.snapshot(s)) })
}

fn add_dose(
  wounded: Option(VivaId),
) -> fn(Dict(VivaId, Float), ResonanceEvent) -> Dict(VivaId, Float) {
  fn(dose, event: ResonanceEvent) {
    use <- bool.guard(Some(event.source) != wounded, dose)
    use before <- dict.upsert(dose, event.target)
    option.unwrap(before, 0.0) +. event.intensity *. protocol.dt
  }
}

/// Every listener feels every speaker that has another number.
fn hear(
  listeners: List(SoulState),
  speakers: List(VivaState),
  rule: Rule,
  now: Int,
  ledger: Ledger,
) -> #(List(SoulState), Ledger, List(ResonanceEvent)) {
  let #(_, events) = resonance.exchange(speakers, views(listeners), now, rule)
  let #(shift, listeners) = {
    use shift, listener <- list.map_fold(listeners, 0.0)
    use #(shift, listener), event <- list.fold(events, #(shift, listener))
    use <- bool.guard(event.target != listener.id, #(shift, listener))
    let moved = soul.resonate(listener, event)
    #(shift +. pad.distance(listener.emotional.pad, moved.emotional.pad), moved)
  }
  let possible = list.length(partners(listeners, speakers))
  #(listeners, resonance.record(ledger, events, possible:, shift:), events)
}

fn partners(
  listeners: List(SoulState),
  speakers: List(VivaState),
) -> List(#(SoulState, VivaState)) {
  use listener <- list.flat_map(listeners)
  use speaker <- list.filter_map(speakers)
  case listener.id == speaker.id {
    True -> Error(Nil)
    False -> Ok(#(listener, speaker))
  }
}

/// One second. `replay` takes the next one from the tape.
fn second(company: Company, arm: Arm, graded: Rule, now: Int) -> Company {
  let #(heard, tape) = case company.tape {
    [] -> #(Take([], []), [])
    [take, ..tape] -> #(take, tape)
  }
  let #(company, _) = {
    use #(company, ticks), i <- list.fold(
      range.range_inclusive(0, protocol.hz - 1),
      #(Company(..company, tape:, take: Take([], [])), heard.ticks),
    )
    let #(recorded, ticks) = case ticks {
      [] -> #([], [])
      [recorded, ..ticks] -> #(recorded, ticks)
    }
    #(tick(company, arm, graded, recorded, now * protocol.hz + i), ticks)
  }
  let end = case arm {
    Shuffled -> views(company.strangers)
    Replay -> heard.end
    Off | Exact | Graded -> views(company.souls)
  }
  Company(..company, take: Take(list.reverse(company.take.ticks), end))
}

/// A recording heard `seconds` late. Before that there is nothing older to
/// hear, so it starts on time and then goes back to its beginning.
@internal
pub fn delayed(tape: List(Take), seconds: Int) -> List(Take) {
  list.append(list.take(tape, seconds), tape)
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
  Moment(id: Int, place: Int, mood: Float, hostile: Bool, dead: Bool, pad: Pad)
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
    /// What each of the others received from her in the minute after the blows
    dose: Dict(VivaId, Float),
    /// What is still to be heard, and what was recorded, the last second first
    tape: List(Take),
    recorded: List(Take),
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
  field_hearing(
    plan,
    seed,
    arm,
    graded,
    hurt,
    field_tape(plan, seed, arm, graded),
  )
}

/// What an arm hears from a recording: nothing, except in `replay`.
fn field_tape(plan: Plan, seed: Int, arm: Arm, graded: Rule) -> List(Take) {
  case arm {
    Off | Exact | Graded | Shuffled -> []
    Replay -> delayed(record_field(plan, seed, graded), replay_delay)
  }
}

/// The graded field where nobody is struck, one take per second.
@internal
pub fn record_field(plan: Plan, seed: Int, graded: Rule) -> List(Take) {
  live_field(plan, seed, Graded, graded, False, [], True).recorded
  |> list.reverse
}

/// `field`, hearing a given recording. Only `replay` listens to it.
@internal
pub fn field_hearing(
  plan: Plan,
  seed: Int,
  arm: Arm,
  graded: Rule,
  hurt: Bool,
  tape: List(Take),
) -> Field {
  live_field(plan, seed, arm, graded, hurt, tape, False)
}

fn live_field(
  plan: Plan,
  seed: Int,
  arm: Arm,
  graded: Rule,
  hurt: Bool,
  tape: List(Take),
  recording: Bool,
) -> Field {
  let settlers = protocol.settlers(plan, _, protocol.healed)
  let strangers = case arm {
    Shuffled -> settlers(seed + strangers_apart)
    Off | Exact | Graded | Replay -> []
  }
  let start =
    Field(
      dwellers: settlers(seed),
      strangers:,
      ledger: resonance.new_ledger(),
      moments: [],
      distances: [],
      victim: None,
      dose: dict.new(),
      tape:,
      recorded: [],
    )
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
        ..company(
          protocol.living(dwellers),
          protocol.living(strangers),
          field.tape,
        ),
        ledger: field.ledger,
        wounded: case is_after_blows(now) {
          True -> victim
          False -> None
        },
        dose: field.dose,
      )
      |> second(arm, graded, now)
    let dwellers = protocol.witness(dwellers, company.souls, now, plan)
    Field(
      dwellers: dwellers,
      strangers: protocol.witness(strangers, company.strangers, now, plan),
      ledger: company.ledger,
      moments: [list.map(dwellers, moment), ..field.moments],
      distances: case partners(company.souls, company.take.end) {
        [] -> field.distances
        pairs -> [
          mean(
            list.map(pairs, fn(pair) {
              pad.distance({ pair.0 }.emotional.pad, { pair.1 }.pad)
            }),
          ),
          ..field.distances
        ]
      },
      victim: victim,
      dose: company.dose,
      tape: company.tape,
      recorded: case recording {
        True -> [company.take, ..field.recorded]
        False -> []
      },
    )
  }
  Field(..end, moments: list.reverse(end.moments))
}

fn is_blow(now: Int) -> Bool {
  now == blow_at || now == blow_at + 2 || now == blow_at + 4
}

/// The minute in which `wound_metrics` looks at the others.
fn is_after_blows(now: Int) -> Bool {
  now > wounded_at && now <= wounded_at + at_once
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
    pad: d.state.emotional.pad,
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
// SIMILARITY
// =============================================================================

/// How close a listener is to the wounded soul. `Near` and `Middle` are the
/// similar moods.
@internal
pub type Band {
  Near
  Middle
  Outside
  Far
}

const bands = [
  #(Near, "near"),
  #(Middle, "middle"),
  #(Outside, "outside"),
  #(Far, "far"),
]

@internal
pub fn band(distance: Float) -> Band {
  case distance {
    d if d <. 0.125 -> Near
    d if d <. similar -> Middle
    d if d <. 0.5 -> Outside
    _ -> Far
  }
}

/// Share of the directed pairs of living souls whose moods are similar at the
/// end of a second. All of them belong to the group under study, also in the
/// arms where she hears somebody else.
@internal
pub fn eligible_share(moments: List(List(Moment))) -> Float {
  let #(eligible, all) = {
    use #(eligible, all), moment <- list.fold(moments, #(0, 0))
    let pairs = list.filter(moment, fn(m) { !m.dead }) |> list.combination_pairs
    let close =
      list.count(pairs, fn(pair) {
        pad.distance({ pair.0 }.pad, { pair.1 }.pad) <. similar
      })
    // The distance is the same in both directions.
    #(eligible + 2 * close, all + 2 * list.length(pairs))
  }
  protocol.ratio(int.to_float(eligible), int.to_float(all))
}

/// The directed pair from the wounded soul to one of the others.
@internal
pub type Pair {
  Pair(listener: Int, band: Band, moved: Float, dose: Float)
}

/// How far the wound moved each of the others in the minute after the third
/// blow: the mean PAD distance between her in the struck field and in the
/// spared one, while alive in both.
///
/// The band comes from the smaller of two distances at the end of the last
/// blow, both from the listener of the spared field: to the wounded soul as
/// struck and to her as spared. A pair counts if both souls are alive in both
/// fields then, and all together in at least one second of that minute.
///
/// The dose is what the listener received from the wounded soul in the same
/// minute of the struck field: intensity times seconds. It is descriptive.
@internal
pub fn wounded_pairs(spared: Field, struck: Field) -> List(Pair) {
  let seconds =
    list.zip(spared.moments, struck.moments) |> list.drop(wounded_at - 1)
  case spared.victim, seconds {
    Some(victim), [blow, ..after] -> {
      let after = list.take(after, at_once)
      use spared_moment <- list.filter_map(blow.0)
      let listener = spared_moment.id
      use <- bool.guard(listener == victim, Error(Nil))
      use #(hers, _) <- result.try(alive_in_both(blow, listener))
      use #(calm, wounded) <- result.try(alive_in_both(blow, victim))
      let together =
        list.any(after, fn(second) {
          result.is_ok(alive_in_both(second, listener))
          && result.is_ok(alive_in_both(second, victim))
        })
      use <- bool.guard(!together, Error(Nil))
      let distances = {
        use second <- list.filter_map(after)
        use #(a, b) <- result.map(alive_in_both(second, listener))
        pad.distance(a.pad, b.pad)
      }
      Ok(Pair(
        listener:,
        band: band(float.min(
          pad.distance(hers.pad, wounded.pad),
          pad.distance(hers.pad, calm.pad),
        )),
        moved: mean(distances),
        dose: dict.get(struck.dose, listener) |> result.unwrap(0.0),
      ))
    }
    _, _ -> []
  }
}

/// A soul in the spared and in the struck field at the same second.
fn alive_in_both(
  second: #(List(Moment), List(Moment)),
  id: Int,
) -> Result(#(Moment, Moment), Nil) {
  let find = list.find(_, fn(m: Moment) { m.id == id && !m.dead })
  use spared <- result.try(find(second.0))
  use struck <- result.map(find(second.1))
  #(spared, struck)
}

/// Pairs, `moved` and dose of each band, as sums. Pooled means and a jackknife
/// over seeds need sums, not the mean of each seed.
@internal
pub fn band_metrics(pairs: List(Pair)) -> List(#(String, Float)) {
  use #(band, name) <- list.flat_map(bands)
  let here = list.filter(pairs, fn(pair) { pair.band == band })
  let sum = fn(read: fn(Pair) -> Float) { float.sum(list.map(here, read)) }
  [
    #("moved_pairs_" <> name, int.to_float(list.length(here))),
    #("moved_sum_" <> name, sum(fn(pair) { pair.moved })),
    #("dose_sum_" <> name, sum(fn(pair) { pair.dose })),
  ]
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
  trauma_hearing(seed, arm, graded, hurt, trauma_tape(seed, arm, graded))
}

fn trauma_tape(seed: Int, arm: Arm, graded: Rule) -> List(Take) {
  case arm {
    Off | Exact | Graded | Shuffled -> []
    Replay -> delayed(record_trauma(seed, graded), replay_delay)
  }
}

/// The graded group that nobody hurts, from the first second of the warm-up.
@internal
pub fn record_trauma(seed: Int, graded: Rule) -> List(Take) {
  live_trauma(seed, Graded, graded, False, [], True).2
}

/// `trauma`, hearing a given recording. Only `replay` listens to it.
@internal
pub fn trauma_hearing(
  seed: Int,
  arm: Arm,
  graded: Rule,
  hurt: Bool,
  tape: List(Take),
) -> #(List(#(Float, Float)), Ledger) {
  let #(trace, ledger, _) = live_trauma(seed, arm, graded, hurt, tape, False)
  #(trace, ledger)
}

fn live_trauma(
  seed: Int,
  arm: Arm,
  graded: Rule,
  hurt: Bool,
  tape: List(Take),
  recording: Bool,
) -> #(List(#(Float, Float)), Ledger, List(Take)) {
  let group = protocol.trauma_group(_, protocol.healed)
  let strangers = case arm {
    Shuffled -> group(seed + strangers_apart)
    Off | Exact | Graded | Replay -> []
  }
  let keep = fn(company: Company, recorded) {
    case recording {
      True -> [company.take, ..recorded]
      False -> []
    }
  }
  let #(start, recorded) = {
    use #(company, recorded), now <- list.fold(
      range.range_inclusive(1, protocol.warm_up),
      #(company(group(seed), strangers, tape), []),
    )
    let company = second(company, arm, graded, now)
    #(company, keep(company, recorded))
  }
  let #(company, trace, recorded) = {
    use #(company, trace, recorded), now <- list.fold(
      range.range_inclusive(1, protocol.trauma_seconds),
      #(Company(..start, ledger: resonance.new_ledger()), [], recorded),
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
    #(
      company,
      [protocol.trauma_reading(company.souls), ..trace],
      keep(company, recorded),
    )
  }
  #(list.reverse(trace), company.ledger, list.reverse(recorded))
}

fn trauma_metrics(seed: Int, arm: Arm, graded: Rule) -> List(#(String, Float)) {
  let tape = trauma_tape(seed, arm, graded)
  let #(spared, _) = trauma_hearing(seed, arm, graded, False, tape)
  let #(hurt, ledger) = trauma_hearing(seed, arm, graded, True, tape)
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
  measure(plan, seed, arm, graded, fn(_, _) { [] })
}

/// `run` and the readouts about similarity.
@internal
pub fn run_with_similarity(
  plan: Plan,
  seed: Int,
  arm: Arm,
  graded: Rule,
) -> Run {
  use spared, struck <- measure(plan, seed, arm, graded)
  [
    #("eligible_share", eligible_share(spared.moments)),
    ..band_metrics(wounded_pairs(spared, struck))
  ]
}

fn measure(
  plan: Plan,
  seed: Int,
  arm: Arm,
  graded: Rule,
  more: fn(Field, Field) -> List(#(String, Float)),
) -> Run {
  let tape = field_tape(plan, seed, arm, graded)
  let spared = field_hearing(plan, seed, arm, graded, False, tape)
  let struck = field_hearing(plan, seed, arm, graded, True, tape)
  Run(
    seed,
    protocol.healed,
    list.flatten([
      calm_metrics(plan, spared),
      blow_metrics(spared, struck),
      trauma_metrics(seed, arm, graded),
      more(spared, struck),
    ]),
  )
}

/// Run the four published arms of every seed, each in its own process.
pub fn simulate(plan: Plan, graded: Rule) -> List(#(Arm, Run)) {
  use seed, arm <- each_seed(plan, arms)
  run(plan, seed, arm, graded)
}

/// `simulate` with `replay` as a fifth arm and the readouts about similarity.
pub fn simulate_with_replay(plan: Plan, graded: Rule) -> List(#(Arm, Run)) {
  use seed, arm <- each_seed(plan, arms_with_replay)
  run_with_similarity(plan, seed, arm, graded)
}

fn each_seed(
  plan: Plan,
  arms: List(Arm),
  run: fn(Int, Arm) -> Run,
) -> List(#(Arm, Run)) {
  let jobs = {
    use seed <- list.flat_map(range.range_inclusive(
      plan.first_seed,
      plan.first_seed + plan.seeds - 1,
    ))
    list.map(arms, fn(arm) { #(seed, arm) })
  }
  use #(seed, arm) <- protocol.in_parallel(jobs)
  #(arm, run(seed, arm))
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
  // An arm that did not run has no rows.
  let means = {
    use arm <- list.flat_map(arms_with_replay)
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
