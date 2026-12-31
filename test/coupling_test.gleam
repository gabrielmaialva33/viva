import gleam/list
import gleam/string
import viva/experiments/coupling.{Exact, Graded, Off, Shuffled}
import viva/experiments/module_ablation.{Run} as protocol
import viva/infra/supervisor
import viva/memory/imprint
import viva/soul/resonance
import viva/soul/soul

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
  let assert [off, shuffled, felt] =
    protocol.in_parallel([Off, Shuffled, Graded], in_the_others)
  assert still(off)
  assert still(shuffled)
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
  let company = coupling.Company(souls, [], resonance.new_ledger())
  let after = coupling.tick(company, Exact, rule, 0)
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
