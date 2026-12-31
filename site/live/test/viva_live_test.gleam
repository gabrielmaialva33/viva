import gleam/float
import gleam/list
import gleeunit
import gleeunit/should
import viva/soul/soul
import viva/types
import viva_emotion
import viva_emotion/stimulus
import viva_glyph/glyph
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
/// page and the experiments share the same soul. Noise is off because each
/// target has its own random generator.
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
