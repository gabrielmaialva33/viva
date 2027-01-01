import gleam/float
import gleam/list
import gleeunit
import gleeunit/should
import viva/experiments/module_ablation
import viva/soul/soul
import viva/types
import viva_emotion
import viva_emotion/stimulus
import viva_glyph/glyph
import viva_lab
import viva_live

pub fn main() {
  gleeunit.main()
}

fn live(world, seconds: Int, stay: Bool, calm: Bool) {
  case seconds {
    0 -> world
    _ -> live(viva_live.second(world, stay, calm), seconds - 1, stay, calm)
  }
}

/// The values come from the Erlang build. Both targets run this test, so the
/// page and the experiments share the same soul.
pub fn same_soul_on_both_targets_test() {
  let place = fn(mark) { soul.Enter(glyph.new([mark, mark, mark, mark])) }
  let blow = soul.Stimulate(stimulus.NearDeath, 0.8)
  let state =
    soul.init(1, types.default_config("VIVA"))
    |> soul.advance(place(130))
    |> soul.advance(blow)
    |> steps(3000)
    |> soul.advance(place(70))
    |> steps(600)
    |> soul.advance(place(130))
    |> steps(600)
  let pad = viva_emotion.get_pad(state.emotional)
  let millionths = fn(x: Float) { float.round(x *. 1.0e6) }
  #(
    millionths(pad.pleasure),
    millionths(pad.arousal),
    millionths(pad.dominance),
    millionths(state.body.satiety),
  )
  |> should.equal(#(132_254, 64_075, 47_291, 490_500))
}

fn steps(state: soul.SoulState, left: Int) -> soul.SoulState {
  case left {
    0 -> state
    _ -> steps(soul.advance(state, soul.Step(0.1)), left - 1)
  }
}

pub fn calm_time_heals_test() {
  let hurt = viva_live.new(3) |> viva_live.carry(3) |> viva_live.hurt
  let healed = live(hurt, 900, True, True)
  should.be_true(viva_live.look(hurt).trust <. 0.01)
  should.be_true(viva_live.look(healed).trust >. 0.99)
}

pub fn three_quick_blows_kill_and_the_next_life_remembers_test() {
  let dead =
    list.fold([1, 2, 3], viva_live.new(3), fn(w, _) { viva_live.hurt(w) })
  let view = viva_live.look(dead)
  should.equal(#(view.dead, view.cause), #(True, "despair"))
  let next = viva_live.look(viva_live.next_life(dead))
  should.equal(#(next.dead, next.life), #(False, 2))
  should.be_true(next.memories > 0)
  should.equal(#(next.harms_here, next.harms_before), #(0, 3))
}

/// Company feels good, a fright feels bad, and the dead feel neither.
pub fn company_pleases_and_a_fright_alarms_test() {
  let world = live(viva_live.new(3), 60, True, True)
  let before = viva_live.look(world)
  let kind = viva_live.look(viva_live.comfort(world))
  let scared = viva_live.look(viva_live.scare(world))
  should.be_true(kind.pleasure >. before.pleasure)
  should.be_true(scared.pleasure <. before.pleasure)
  should.be_true(scared.arousal >. before.arousal)
  should.equal(#(kind.event, scared.event), #("kind", "hurt"))

  let dead =
    list.fold([1, 2, 3], viva_live.new(3), fn(w, _) { viva_live.hurt(w) })
  should.equal(viva_live.comfort(dead), dead)
  should.equal(viva_live.scare(dead), dead)
}

/// The page explains her with these numbers, so they have to be the ones the
/// rules use.
pub fn the_page_reads_the_numbers_of_the_rules_test() {
  let view =
    viva_live.new(3)
    |> viva_live.carry(3)
    |> live(40, True, True)
    |> viva_live.hurt
    |> live(10, True, True)
    |> viva_live.look
  let gap = view.habit -. view.pleasure
  should.be_true(gap >. 0.0)
  view.leaving
  |> float.loosely_equals(
    0.1 /. { 1.0 +. float.exponential(-20.0 *. gap) },
    1.0e-12,
  )
  |> should.be_true
  should.be_true(float.loosely_equals(view.lived_here, 50.0, 1.0e-6))
  should.be_true(float.loosely_equals(view.calm_here, 10.0, 1.0e-6))
  let needs = { view.satiety +. view.energy +. view.rest } /. 3.0
  view.wellbeing
  |> float.loosely_equals(needs -. view.stress /. 2.0, 1.0e-12)
  |> should.be_true
}

/// Kept where there is no food, her body gives out, and the page can tell why
/// before it happens.
pub fn an_unfed_body_ends_by_stress_test() {
  let #(before, after) =
    until_dead(viva_live.new(3) |> viva_live.carry(0), 20_000)
  should.equal(#(after.dead, after.cause), #(True, "body"))
  should.be_true(after.stress >. 0.7 && after.wellbeing <. 0.3)
  should.be_false(before.stress >. 0.7 && before.wellbeing <. 0.3)
}

fn until_dead(world, seconds: Int) {
  let next = viva_live.second(world, True, True)
  case viva_live.look(next).dead || seconds == 0 {
    True -> #(viva_live.look(world), viva_live.look(next))
    False -> until_dead(next, seconds - 1)
  }
}

/// Reading her never moves her: same place, same feelings, same dice.
pub fn looking_changes_nothing_test() {
  let watched =
    list.repeat(Nil, 600)
    |> list.fold(viva_live.new(11), fn(world, _) {
      viva_live.look(world)
      let world = viva_live.second(world, False, False)
      viva_live.look(world)
      world
    })
  viva_live.look(watched)
  |> should.equal(viva_live.look(live(viva_live.new(11), 600, False, False)))
}

/// The village asks about a place while she is somewhere else, and about a fear
/// that came from the life before.
pub fn every_place_is_read_from_anywhere_test() {
  let there =
    viva_live.new(3)
    |> viva_live.carry(3)
    |> live(40, True, True)
    |> viva_live.hurt
    |> live(10, True, True)
  let view = viva_live.look(there)
  let brambles = fn(world) {
    list.find(viva_live.places(world), fn(known) { known.place == 3 })
  }
  let assert Ok(seen) = brambles(there)
  should.equal(#(seen.harms, seen.lived, seen.calm, seen.trust), #(
    1,
    view.lived_here,
    view.calm_here,
    view.trust,
  ))
  let home = viva_live.carry(there, 1) |> live(30, True, True)
  should.equal(brambles(home), Ok(seen))
  should.equal(brambles(viva_live.next_life(home)), Ok(seen))
}

/// One whole job of the healing experiment, noise included: eight souls for an
/// hour and the twins. These are the numbers behind experiments/healing.
pub fn same_experiment_on_both_targets_test() {
  let module_ablation.Run(metrics:, ..) = viva_lab.healing_run(0, 1, 201)
  let expected = [
    #("survival", 0.8111111111111111),
    #("hostile_share", 0.23467465753424657),
    #("harms_per_hour", 47.157534246575345),
    #("hungry_share", 0.014126712328767123),
    #("mood", 0.2874097232504234),
    #("left_before_harm", 0.5452380952380952),
    #("late_hostile_share", 0.2659259259259259),
    #("recovery_seconds", 458.0),
    #("lasting_harm", 0.051081549607630915),
    #("contagion", 0.0000789939806144416),
    #("return_echo", 0.0000005380134536321173),
  ]
  list.map(metrics, fn(m) { m.0 })
  |> should.equal(list.map(expected, fn(m) { m.0 }))
  use #(got, wanted) <- list.each(list.zip(metrics, expected))
  float.loosely_equals(got.1, wanted.1, 1.0e-12) |> should.be_true
}
