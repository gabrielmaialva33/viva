import gleam/dict
import gleam/float
import gleam/list
import gleam/option.{None, Some}
import viva/infra/supervisor
import viva/memory/memory
import viva/soul/pad_glyph
import viva/soul/soul
import viva/types
import viva_emotion/pad.{type Pad}
import viva_emotion/stimulus
import viva_glyph/glyph

const steps = 100

fn born(influence: Float) -> soul.SoulState {
  soul.init(
    1,
    types.VivaConfig(
      ..types.default_config("memory"),
      memory_influence: influence,
    ),
  )
}

fn live(state: soul.SoulState, ticks: Int, dt: Float) -> soul.SoulState {
  list.fold(list.repeat(Nil, ticks), state, fn(s, _) {
    soul.advance(s, soul.Step(dt))
  })
}

fn mood(state: soul.SoulState) -> Pad {
  state.emotional.pad
}

fn with_past(state: soul.SoulState, context: glyph.Glyph, feeling: Pad) {
  let bank =
    list.fold([1, 2, 3], state.karma_bank, fn(bank, _) {
      memory.store(bank, pad_glyph.encode(feeling), context, None, 1.0)
    })
  soul.SoulState(..state, karma_bank: bank)
}

pub fn returning_to_a_painful_place_lowers_mood_test() {
  let place = glyph.new([9, 9, 9, 9])
  let elsewhere = glyph.new([4, 3, 2, 1])
  let hurt = with_past(born(0.3), place, pad.new(-0.9, 0.6, -0.6))
  let loved = with_past(born(0.3), place, pad.new(0.9, 0.2, 0.5))
  let visit = fn(state, context) {
    mood(live(soul.advance(state, soul.Enter(context)), steps, 0.1)).pleasure
  }

  let neutral = visit(born(0.3), place)
  assert visit(hurt, place) <. neutral -. 0.02
  assert visit(loved, place) >. neutral +. 0.02
  // The same past stays silent anywhere else.
  assert visit(hurt, elsewhere) == visit(born(0.3), elsewhere)
}

pub fn zero_influence_makes_memories_inert_test() {
  let place = glyph.new([9, 9, 9, 9])
  let run = fn(state) {
    live(soul.advance(state, soul.Enter(place)), steps, 0.1)
  }
  let hurt = with_past(born(0.0), place, pad.new(-0.9, 0.6, -0.6))
  assert mood(run(hurt)) == mood(run(born(0.0)))
}

pub fn first_experience_does_not_recall_itself_test() {
  let once = soul.advance(born(0.3), soul.Stimulate(stimulus.Rejection, 1.0))
  assert once.recollection == None
  let twice = soul.advance(once, soul.Stimulate(stimulus.Rejection, 1.0))
  let assert Some(recalled) = twice.recollection
  assert recalled.feeling.pleasure <. 0.0
  assert recalled.confidence <. 1.0
}

pub fn evoked_feeling_fades_away_test() {
  let place = glyph.new([9, 9, 9, 9])
  let hurt = with_past(born(0.3), place, pad.new(-0.9, 0.6, -0.6))
  let entered = soul.advance(hurt, soul.Enter(place))
  let assert Some(at_first) = entered.recollection
  let assert Some(later) = live(entered, 600, 1.0).recollection
  assert later.confidence <. at_first.confidence *. 0.4
  assert live(entered, 6000, 1.0).recollection == None
}

pub fn memories_alone_do_not_cause_despair_test() {
  // A whole bank of the worst possible past, at the default influence.
  let place = glyph.neutral()
  let worst = pad.new(-1.0, 1.0, -1.0)
  let hurt =
    list.fold(
      list.repeat(Nil, 50),
      born(types.default_memory_influence),
      fn(state, _) { with_past(state, place, worst) },
    )
  let state = live(soul.advance(hurt, soul.Enter(place)), 3000, 0.1)
  assert mood(state).pleasure >. -0.7
}

pub fn forgetting_ignores_the_tick_rate_test() {
  let place = glyph.new([9, 9, 9, 9])
  let recalled = fn(ticks, dt) {
    let hurt = with_past(born(0.3), place, pad.new(-0.9, 0.6, -0.6))
    let later = soul.advance(live(hurt, ticks, dt), soul.Enter(place))
    let assert Some(r) = later.recollection
    r.confidence
  }
  assert float.loosely_equals(
    recalled(7200, 0.5),
    recalled(3600, 1.0),
    tolerating: 0.000001,
  )
  assert recalled(3600, 1.0) <. recalled(1, 1.0)
}

pub fn a_full_bank_forgets_the_weakest_test() {
  let context = glyph.neutral()
  let store = fn(bank, intensity) {
    memory.store(bank, glyph.new([9, 9, 9, 9]), context, None, intensity)
  }
  let bank = store(store(memory.new(1), 1.0), 0.4)
  let bank =
    list.fold(list.repeat(Nil, memory.capacity), bank, fn(b, _) {
      store(b, 0.8)
    })
  assert list.length(bank.memories) == memory.capacity
  let ids = list.map(bank.memories, fn(m) { m.id })
  assert list.contains(ids, 1)
  assert !list.contains(ids, 2)
}

pub fn age_counts_seconds_not_ticks_test() {
  let slow = live(born(0.3), 10, 1.0)
  let fast = live(born(0.3), 100, 0.1)
  assert float.loosely_equals(slow.age, fast.age, tolerating: 0.000001)
  assert slow.tick_count != fast.tick_count
}

pub fn old_age_ends_the_life_but_keeps_the_lifespan_test() {
  let config = types.VivaConfig(..types.default_config("elder"), lifespan: 0.55)
  let assert Ok(member) = soul.start_from_state(soul.init(1, config))
  let assert Ok(sup) =
    supervisor.start_with_souls(dict.from_list([#(1, member)]))
  let tick = fn(times) {
    list.each(list.repeat(Nil, times), fn(_) {
      supervisor.global_tick(sup, 0.1)
    })
    let assert Ok(current) = dict.get(supervisor.get_state(sup).souls, 1)
    soul.get_state(current)
  }
  assert tick(5).life_number == 1
  let reborn = tick(1)
  assert reborn.life_number == 2
  assert reborn.lifespan == 0.55
  assert reborn.age <. 0.2
}
