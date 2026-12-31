import gleam/dict
import gleam/float
import gleam/list
import gleam/option.{Some}
import gleam/string
import viva/experiments/coupling.{
  type Moment, Exact, Far, Field, Graded, Middle, Moment, Near, Off, Outside,
  Pair, Replay, Shuffled, Take,
}
import viva/experiments/module_ablation.{Run} as protocol
import viva/infra/supervisor
import viva/memory/imprint
import viva/soul/resonance
import viva/soul/soul
import viva/utils/range
import viva_emotion/pad.{Pad}
import viva_glyph/glyph

const seed = 93

const rule =
  resonance.Graded(reach: coupling.default_reach, gain: coupling.default_gain)

/// Long enough for the three blows and what follows them.
fn plan() {
  coupling.plan(seed, 1, 700)
}

fn metric(metrics: List(#(String, Float)), name: String) -> Float {
  let assert Ok(value) = list.key_find(metrics, name)
  value
}

/// Imprinting draws random vectors outside the seeded streams, and nothing the
/// souls feel depends on them.
fn seeded(dwellers: List(protocol.Dweller)) -> List(protocol.Dweller) {
  use d <- list.map(dwellers)
  let state = soul.SoulState(..d.state, imprint: imprint.new_default())
  protocol.Dweller(..d, state: state)
}

/// What the blow changes in the souls that did not take it.
fn in_the_others(arm: coupling.Arm) -> List(#(String, Float)) {
  let field = coupling.field(plan(), seed, arm, rule, _)
  let changes = coupling.blow_metrics(field(False), field(True))
  assert metric(changes, "own_mood_at_once") <. 0.0
  list.filter(changes, fn(m) { string.starts_with(m.0, "others_") })
}

pub fn the_exact_arm_is_the_published_protocol_test() {
  let field = coupling.field(plan(), seed, Exact, rule, False)
  assert seeded(field.dwellers) == seeded(protocol.first_life(plan(), seed))

  let #(trace, _) = coupling.trauma(seed, Exact, rule, True)
  assert trace == protocol.trauma_trace(seed, protocol.healed, True)
}

pub fn without_resonance_nothing_is_heard_test() {
  let field = coupling.field(plan(), seed, Off, rule, False)
  assert field.ledger == resonance.new_ledger()
  let alone = protocol.Modules(..protocol.healed, resonance: False)
  assert coupling.trauma(seed, Off, rule, True).0
    == protocol.trauma_trace(seed, alone, True)
}

pub fn a_blow_reaches_only_who_can_hear_it_test() {
  let still = fn(changes: List(#(String, Float))) {
    list.all(changes, fn(m) { m.1 == 0.0 })
  }
  let assert [off, shuffled, replay, felt] =
    protocol.in_parallel([Off, Shuffled, Replay, Graded], in_the_others)
  assert still(off)
  assert still(shuffled)
  assert still(replay)
  assert metric(felt, "others_mood_at_once") <. 0.0
}

pub fn strangers_live_as_a_graded_group_of_their_own_test() {
  let shuffled = coupling.field(plan(), seed, Shuffled, rule, True)
  let elsewhere = coupling.field(plan(), seed + 2_000_000, Graded, rule, False)
  assert seeded(shuffled.strangers) == seeded(elsewhere.dwellers)
  assert shuffled.ledger.events > 0
}

pub fn a_tick_counts_what_the_coordinator_would_send_test() {
  let souls =
    protocol.settlers(plan(), seed, protocol.healed) |> protocol.living
  let after = coupling.tick(coupling.company(souls, [], []), Exact, rule, [], 0)
  let stepped = list.map(souls, soul.advance(_, soul.Step(protocol.dt)))
  let #(_, events) =
    supervisor.propagate_snapshots(list.map(stepped, soul.snapshot), 0)
  assert after.ledger.events == list.length(events)
  assert after.ledger.possible == 8 * 7
}

pub fn a_run_repeats_and_has_every_outcome_test() {
  let plan = coupling.plan(seed, 1, 900)
  let assert [run, again] =
    protocol.in_parallel([seed, seed], coupling.run(plan, _, Graded, rule))
  assert run == again
  let names = list.map(run.metrics, fn(m) { m.0 })
  assert names == list.unique(names)
  list.each(
    [
      "resonance_rate", "resonance_intensity", "resonance_seconds",
      "memory_mood", "recovery_seconds", "hostile_share", "contagion",
    ],
    fn(name) {
      assert list.contains(names, name)
    },
  )
}

pub fn rows_compare_only_what_both_arms_have_test() {
  let run = fn(seed, value, heard) {
    Run(seed, protocol.healed, [
      #("mood", value),
      ..case heard {
        True -> [#("resonance_shift", 0.5)]
        False -> []
      }
    ])
  }
  let results = [
    #(Off, run(1, 0.1, False)),
    #(Off, run(2, 0.3, False)),
    #(Exact, run(1, 0.1, False)),
    #(Exact, run(2, 0.3, False)),
    #(Graded, run(1, 0.2, True)),
    #(Graded, run(2, 0.4, True)),
    #(Shuffled, run(1, 0.2, True)),
    #(Shuffled, run(2, 0.4, True)),
  ]
  let rows = coupling.rows(results)
  assert list.contains(rows, "graded-off,mood,0.1,0.0")
  assert list.contains(rows, "graded-shuffled,resonance_shift,0.0,0.0")
  assert !list.any(rows, string.starts_with(_, "graded-exact,resonance_shift"))
  assert list.length(coupling.seed_rows(results)) == 13
}

// --- Replay -------------------------------------------------------------------

/// Used up by the first pilot. The seeds of the preregistration must not run
/// here.
const pilot = 20_000

pub fn a_replay_on_time_is_the_graded_arm_test() {
  let live = coupling.field(plan(), pilot, Graded, rule, False)
  let tape = coupling.record_field(plan(), pilot, rule)
  let replay = coupling.field_hearing(plan(), pilot, Replay, rule, False, tape)
  assert list.length(tape) == plan().field_seconds
  assert seeded(replay.dwellers) == seeded(live.dwellers)
  assert replay.moments == live.moments
  assert replay.ledger == live.ledger
  assert replay.distances == live.distances
  assert live.ledger.events > 0

  let tape = coupling.record_trauma(pilot, rule)
  assert list.length(tape) == protocol.warm_up + protocol.trauma_seconds
  assert coupling.trauma_hearing(pilot, Replay, rule, False, tape)
    == coupling.trauma(pilot, Graded, rule, False)
}

pub fn a_late_replay_parts_from_the_graded_arm_after_the_delay_test() {
  assert coupling.replay_delay == 60
  let live = coupling.field(plan(), pilot, Graded, rule, False)
  let replay = coupling.field(plan(), pilot, Replay, rule, False)
  assert list.take(replay.moments, 60) == list.take(live.moments, 60)
  assert list.drop(replay.moments, 60) |> list.take(1)
    != list.drop(live.moments, 60) |> list.take(1)
}

pub fn a_late_tape_starts_on_time_and_then_goes_back_test() {
  let take = fn(tick) {
    Take(
      [[resonance.VivaState(1, pad.neutral(), glyph.neutral(), True, tick)]],
      [],
    )
  }
  let tape = list.map([1, 2, 3, 4], take)
  assert coupling.delayed(tape, 0) == tape
  // Second 3 hears second 1, second 4 hears second 2.
  assert list.take(coupling.delayed(tape, 2), 4) == list.map([1, 2, 1, 2], take)
}

pub fn a_replay_hears_seven_recorded_partners_and_never_herself_test() {
  let souls =
    protocol.settlers(plan(), pilot, protocol.healed) |> protocol.living
  let assert [Take(ticks: [recorded, ..], ..), ..] =
    coupling.record_field(coupling.plan(pilot, 1, 1), pilot, rule)
  let hear = fn(recorded) {
    coupling.tick(coupling.company(souls, [], []), Replay, rule, recorded, 0)
  }
  assert hear(recorded).ledger.possible == 8 * 7

  // Her own recording alone reaches the other seven, not her.
  let assert [own, ..] = recorded
  let after = hear([own])
  assert after.ledger.possible == 7
  let silent = hear([])
  let mood = fn(company: coupling.Company, id) {
    let assert Ok(s) = list.find(company.souls, fn(s) { s.id == id })
    s.emotional.pad
  }
  assert mood(after, own.id) == mood(silent, own.id)
  assert silent.ledger.events == 0
}

pub fn a_wound_changes_nothing_in_who_hears_a_recording_test() {
  let tape = coupling.record_trauma(pilot, rule) |> coupling.delayed(60)
  let trace = fn(hurt) {
    coupling.trauma_hearing(pilot, Replay, rule, hurt, tape).0
  }
  let spared = trace(False)
  let hurt = trace(True)
  assert list.map(spared, fn(p) { p.1 }) == list.map(hurt, fn(p) { p.1 })
  assert list.map(spared, fn(p) { p.0 }) != list.map(hurt, fn(p) { p.0 })
}

// --- Similarity -----------------------------------------------------------------

fn at(id: Int, pleasure: Float) -> Moment {
  Moment(
    id:,
    place: 0,
    mood: pleasure,
    hostile: False,
    dead: False,
    pad: Pad(pleasure, 0.0, 0.0),
  )
}

fn dead(m: Moment) -> Moment {
  Moment(..m, dead: True)
}

/// A field of 700 s where soul 1 would be struck. `see` gives each second.
fn seen(see: fn(Int) -> List(Moment)) -> coupling.Field {
  Field(
    dwellers: [],
    strangers: [],
    ledger: resonance.new_ledger(),
    moments: list.map(range.range_inclusive(1, 700), see),
    distances: [],
    victim: Some(1),
    dose: dict.new(),
    tape: [],
    recorded: [],
  )
}

fn near(a: Float, b: Float) -> Bool {
  float.loosely_equals(a, b, tolerating: 1.0e-9)
}

pub fn bands_split_the_reach_in_half_test() {
  assert list.map(
      [0.0, 0.1249, 0.125, 0.2499, 0.25, 0.4999, 0.5, 3.0],
      coupling.band,
    )
    == [Near, Near, Middle, Middle, Outside, Outside, Far, Far]
}

pub fn eligible_pairs_are_the_close_ones_among_the_living_test() {
  // 1-2 are close, 3 is at the limit from 1 and 4 is dead.
  let moment = [at(1, 0.0), at(2, 0.125), at(3, 0.25), dead(at(4, 0.0))]
  // 1-2 and 2-3 of three pairs.
  assert near(coupling.eligible_share([moment]), 2.0 /. 3.0)
  // Every pair of every second weighs the same.
  let alone = [at(1, 0.0), dead(at(2, 0.0)), dead(at(3, 0.0)), at(4, 0.9)]
  assert near(coupling.eligible_share([moment, alone]), 2.0 /. 4.0)
  assert coupling.eligible_share([[at(1, 0.0)]]) == 0.0
}

pub fn the_band_is_the_closest_she_is_struck_or_spared_test() {
  let others = [at(2, 0.0), at(3, -0.6), at(4, 0.7), at(5, 0.4)]
  let spared = seen(fn(_) { [at(1, 0.1), ..others] })
  let struck = seen(fn(_) { [at(1, -0.4), ..others] })
  let pairs = coupling.wounded_pairs(spared, struck)
  // Soul 3 is far from her as spared and close to her as struck.
  assert list.map(pairs, fn(p) { #(p.listener, p.band) })
    == [#(2, Near), #(3, Middle), #(4, Far), #(5, Outside)]
  assert list.all(pairs, fn(p) { p.moved == 0.0 && p.dose == 0.0 })
}

pub fn moved_covers_the_minute_after_the_last_blow_test() {
  let spared = seen(fn(_) { [at(1, 0.0), at(2, 0.0), at(3, 0.9)] })
  // Before 605 s and after 664 s nothing counts, however large.
  let struck =
    seen(fn(now) {
      let moved = case now {
        _ if now < 605 || now > 664 -> 1.0
        _ if now <= 634 -> 0.2
        _ -> 0.0
      }
      [at(1, -0.5), at(2, moved), at(3, 0.9)]
    })
  let struck = Field(..struck, dose: dict.from_list([#(2, 1.5), #(9, 7.0)]))
  let assert [two, three] = coupling.wounded_pairs(spared, struck)
  assert near(two.moved, 0.1)
  assert two.dose == 1.5
  // Her own move does not choose her band: it is read in the spared field.
  assert two.band == Near
  assert three == Pair(3, Far, 0.0, 0.0)
}

pub fn only_the_living_make_a_pair_test() {
  let all = [at(1, 0.0), at(2, 0.0), at(3, 0.0)]
  let count = fn(see) {
    list.map(coupling.wounded_pairs(seen(fn(_) { all }), seen(see)), fn(p) {
      p.listener
    })
  }
  let kill = fn(id, from) {
    fn(now) {
      use m <- list.map(all)
      case m.id == id && now >= from {
        True -> dead(m)
        False -> m
      }
    }
  }
  assert count(kill(9, 0)) == [2, 3]
  assert count(kill(2, 604)) == [3]
  assert count(kill(1, 604)) == []
  // Alive at the last blow, but not one second together afterwards.
  assert count(kill(2, 605)) == [3]
  assert count(kill(1, 605)) == []
  assert count(kill(2, 606)) == [2, 3]
  // A dead second does not enter the mean.
  let struck =
    seen(fn(now) {
      [
        at(1, 0.0),
        case now > 614 {
          True -> dead(at(2, 1.0))
          False -> at(2, 0.3)
        },
      ]
    })
  let assert [pair] = coupling.wounded_pairs(seen(fn(_) { all }), struck)
  assert near(pair.moved, 0.3)
}

pub fn bands_are_printed_as_sums_test() {
  let metrics =
    coupling.band_metrics([
      Pair(2, Near, 0.25, 2.0),
      Pair(3, Near, 0.5, 1.0),
      Pair(4, Far, 0.125, 0.0),
    ])
  assert list.length(metrics) == 12
  assert metric(metrics, "moved_pairs_near") == 2.0
  assert metric(metrics, "moved_sum_near") == 0.75
  assert metric(metrics, "dose_sum_near") == 3.0
  assert metric(metrics, "moved_pairs_middle") == 0.0
  assert metric(metrics, "moved_sum_far") == 0.125
}

pub fn the_dose_is_what_the_wounded_soul_sent_test() {
  let souls =
    protocol.settlers(plan(), pilot, protocol.healed) |> protocol.living
  let strangers =
    protocol.settlers(plan(), pilot + 1, protocol.healed) |> protocol.living
  let after = fn(arm, wounded) {
    let company = coupling.company(souls, strangers, [])
    coupling.tick(coupling.Company(..company, wounded:), arm, rule, [], 0)
  }
  let from_everyone =
    list.map(souls, fn(s) { after(Graded, Some(s.id)).dose })
    |> list.flat_map(dict.values)
    |> float.sum
  let after_one = after(Graded, Some(1))
  assert near(from_everyone, after_one.ledger.intensity *. protocol.dt)
  assert !dict.has_key(after_one.dose, 1)
  assert after(Graded, option.None).dose == dict.new()
  // A stranger with the number of the wounded soul is somebody else.
  let shuffled = after(Shuffled, Some(1))
  assert shuffled.ledger.events > 0
  assert shuffled.dose == dict.new()
}

pub fn similarity_only_adds_readouts_test() {
  let plan = coupling.plan(pilot, 1, 900)
  let assert [published, more] =
    protocol.in_parallel([coupling.run, coupling.run_with_similarity], fn(run) {
      run(plan, pilot, Graded, rule)
    })
  assert list.take(more.metrics, list.length(published.metrics))
    == published.metrics
  let added = list.drop(more.metrics, list.length(published.metrics))
  assert list.length(added) == 13
  let names = list.map(more.metrics, fn(m) { m.0 })
  assert names == list.unique(names)
  assert coupling.arms == [Off, Exact, Graded, Shuffled]
}
