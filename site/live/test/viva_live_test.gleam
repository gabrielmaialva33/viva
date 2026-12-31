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
