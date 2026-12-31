import gleam/dict
import gleam/erlang/process
import gleam/float
import gleam/int
import gleam/list
import gleam/result
import gleam/string
import viva/experiments/inheritance.{
  type Arm, Condition, Empty, Other, Own, Places, Shuffled,
}
import viva/experiments/module_ablation.{type Dweller, Run} as protocol
import viva/infra/supervisor
import viva/lifecycle/creator
import viva/memory/memory
import viva/soul/soul.{type SoulState}
import viva/types
import viva_emotion/stimulus
import viva_glyph/glyph
import viva_math/random

const seed = 77

/// Short lives, long enough for memories of several places.
fn first_life() -> List(Dweller) {
  protocol.first_life(inheritance.plan(seed, 1, 300), seed)
}

fn states(dwellers: List(Dweller)) -> List(SoulState) {
  list.map(dwellers, fn(d) { d.state })
}

fn pasts(group: List(SoulState), arm: Arm) -> List(types.Past) {
  inheritance.bequests(group, arm, seed)
}

fn contexts(past: types.Past) -> List(String) {
  list.map(past.memories, fn(m) { glyph.to_string(m.context_glyph) })
}

fn without_context(past: types.Past) -> List(memory.GlyphMemory) {
  list.map(past.memories, fn(m) {
    memory.GlyphMemory(..m, context_glyph: glyph.neutral())
  })
}

fn same_items(a: List(a), b: List(a)) -> Bool {
  list.length(a) == list.length(b)
  && list.all(a, fn(x) {
    list.count(a, fn(y) { y == x }) == list.count(b, fn(y) { y == x })
  })
}

pub fn each_arm_hands_over_what_it_says_test() {
  let group = states(first_life())
  let own = pasts(group, Own)
  // The same past that `soul.heir` gives in production.
  let config = types.default_config("next")
  assert own == list.map(group, fn(s) { soul.heir(s, config).past })
  assert list.all(own, fn(p) { list.length(p.memories) > 1 })

  assert list.all(pasts(group, Empty), fn(p) { p == types.no_past })
  assert list.map(pasts(group, Places), fn(p) { #(p.memories, p.places) })
    == list.map(own, fn(p) { #([], p.places) })
}

pub fn the_donor_is_another_soul_born_in_the_same_place_test() {
  let group = states(first_life())
  let own = pasts(group, Own)
  let other = pasts(group, Other)
  let owner = fn(past) {
    let assert Ok(#(state, _)) =
      list.find(list.zip(group, own), fn(pair) { pair.1 == past })
    state.id
  }
  list.each(list.zip(group, other), fn(pair) {
    let donor = owner(pair.1)
    assert donor != { pair.0 }.id
    assert donor % 4 == { pair.0 }.id % 4
  })
  // The group as a whole inherits exactly the same memories.
  assert same_items(own, other)
}

pub fn a_shuffle_only_breaks_the_link_to_the_place_test() {
  let group = states(first_life())
  let own = pasts(group, Own)
  let shuffled = pasts(group, Shuffled)
  assert shuffled == pasts(group, Shuffled)
  assert shuffled != inheritance.bequests(group, Shuffled, seed + 1)
  list.each(list.zip(own, shuffled), fn(pair) {
    let #(own, shuffled) = pair
    assert shuffled.places == own.places
    assert without_context(shuffled) == without_context(own)
    assert same_items(contexts(shuffled), contexts(own))
    // A soul that remembers a single place has nothing to exchange.
    let places = list.length(list.unique(contexts(own)))
    assert { contexts(shuffled) != contexts(own) } == { places > 1 }
  })
  // Each soul has a stream of its own, apart from the noise and the world.
  assert list.map(shuffled, contexts)
    == list.map2(group, own, fn(state, past) {
      let stream = random.from_int(seed * 1000 + 700 + state.id)
      random.shuffle(stream, contexts(past)).0
    })
  assert list.count(own, fn(p) { list.length(list.unique(contexts(p))) > 1 })
    > 4
}

/// At rebirth the arms differ in the past and in nothing else.
pub fn a_newborn_differs_only_in_its_past_test() {
  let group = states(first_life())
  let newborns = fn(arm) {
    list.map2(group, pasts(group, arm), fn(state, past) {
      let assert #(_, Ok(next)) =
        inheritance.passage(creator.new(), state, past, seed)
      next
    })
  }
  let unmarked = fn(state: SoulState) {
    soul.SoulState(
      ..state,
      karma_bank: memory.KarmaBank(..state.karma_bank, memories: [], next_id: 1),
      safety: { soul.init(1, types.default_config("blank")) }.safety,
    )
  }
  let reference = list.map(newborns(Empty), unmarked)
  assert list.length(list.unique(list.map(reference, fn(s) { s.noise_seed })))
    == list.length(group)
  use arm <- list.each(inheritance.arms)
  assert list.map(newborns(arm), unmarked) == reference
  // Memories of another soul must not count as made in this life.
  assert list.all(newborns(arm), fn(s) { memory.own(s.karma_bank) == [] })
}

/// The world draws the same numbers for a soul in every arm, whatever it does.
pub fn every_arm_consumes_the_same_draws_test() {
  let plan = inheritance.plan(seed, 1, 600)
  let first = first_life()
  let after =
    list.map(inheritance.conditions(), inheritance.second_life(
      plan,
      first,
      _,
      seed,
    ))
  let worlds = fn(after: protocol.Afterlife(a)) {
    list.map(after.dwellers, fn(d) { d.world })
  }
  let assert [reference, ..others] = after
  assert worlds(reference) != list.map(first, fn(d) { d.world })
  assert list.all(others, fn(a) { worlds(a) == worlds(reference) })
  // A soul still in its second life has drawn the same noise as its twins.
  list.each(others, fn(other) {
    use #(a, b) <- list.each(list.zip(reference.dwellers, other.dwellers))
    case a.state.life_number, b.state.life_number {
      2, 2 -> {
        assert a.state.noise_seed == b.state.noise_seed
      }
      _, _ -> Nil
    }
  })
  // Different pasts, different lives.
  assert list.length(list.unique(list.map(after, protocol.afterlife_metrics)))
    == list.length(after)
}

/// Same seed, same bytes, and the order of the seeds is kept.
pub fn a_run_is_deterministic_test() {
  let plan = inheritance.plan(seed, 1, 120)
  let once = inheritance.run(plan, seed)
  assert inheritance.run(plan, seed) == once
  assert list.map(once, fn(r) { r.0 }) == inheritance.conditions()
  assert protocol.in_parallel([seed, seed], inheritance.run(plan, _))
    == [once, once]

  let group = states(protocol.first_life(plan, seed))
  let moved =
    list.zip(
      list.flat_map(pasts(group, Own), contexts),
      list.flat_map(pasts(group, Shuffled), contexts),
    )
    |> list.map(fn(pair) { pair.0 != pair.1 })
  let assert Ok(Run(metrics:, ..)) =
    list.key_find(once, Condition(False, Shuffled))
  assert list.key_find(metrics, "moved_memories")
    == Ok(
      int.to_float(list.count(moved, fn(m) { m }))
      /. int.to_float(list.length(moved)),
    )
}

/// With nothing to hand over, bardo and Creator change no outcome: the arm is
/// the reference of the published rebirth experiment. So is `own`, as long as
/// nobody dies twice.
pub fn the_arms_agree_with_the_rebirth_experiment_test() {
  let compared =
    protocol.in_parallel([1, 2, 3], fn(seed) {
      let plan = inheritance.plan(seed, 1, 600)
      let arms = inheritance.run(plan, seed)
      let lives = protocol.lives(plan, [0, types.default_legacy], seed)
      use swapped <- list.map([False, True])
      let of = fn(arm) {
        let assert Ok(Run(metrics:, ..)) =
          list.key_find(arms, Condition(swapped, arm))
        metrics
      }
      let life = fn(legacy) {
        let assert Ok(Run(metrics:, ..)) =
          list.key_find(lives, #(swapped, legacy))
        metrics
      }
      assert list.take(of(Empty), 7) == life(0)
      case list.key_find(of(Own), "early_deaths") {
        Ok(0.0) -> {
          assert list.take(of(Own), 7) == life(types.default_legacy)
          1
        }
        _ -> 0
      }
    })
  assert int.sum(list.flatten(compared)) > 0
}

/// In a deadly world souls die again and again. Whatever they lived since, each
/// rebirth hands over the past of the arm, whole and with nothing added.
pub fn every_death_hands_over_the_same_past_test() {
  let first = first_life()
  let deadly = protocol.Plan(..inheritance.plan(seed, 1, 200), harm_chance: 0.6)
  use arm <- list.each(inheritance.arms)
  let after =
    inheritance.second_life(deadly, first, Condition(False, arm), seed)
  let dwellers = states(after.dwellers)
  assert list.count(dwellers, fn(s) { s.life_number > 2 }) > 4
  let inherited =
    list.map(dwellers, fn(s) {
      list.filter(s.karma_bank.memories, fn(m) {
        m.life_number != s.life_number
      })
    })
  assert inherited == list.map(pasts(states(first), arm), fn(p) { p.memories })
}

/// The early window includes the deaths of its last second.
pub fn the_early_window_counts_its_last_second_test() {
  let after =
    protocol.afterlife(
      inheritance.plan(seed, 1, 600),
      first_life(),
      protocol.healed,
      False,
      Nil,
      fn(_, state) {
        // Born in despair.
        let config =
          types.VivaConfig(..types.default_config("next"), initial_mood: 0.0)
        #(Nil, Ok(soul.init(state.id, config)))
      },
    )
  assert after.deaths > 600
  assert after.early_deaths == after.deaths
  assert after.early_lived == 8 * 600
}

/// A calm life without karma is the only one that ends for good.
pub fn a_liberated_soul_does_not_come_back_test() {
  let calm = soul.init(1, types.default_config("calm"))
  let calm =
    soul.SoulState(
      ..calm,
      karma_bank: memory.KarmaBank(
        ..calm.karma_bank,
        clear_light_proximity: 1.0,
      ),
    )
  let assert #(creator, Error(Nil)) =
    inheritance.passage(creator.new(), calm, types.no_past, seed)
  assert creator.life_registry == []
  // Recognizing the light with karma left is a vow to return.
  let indebted =
    soul.SoulState(
      ..calm,
      karma_bank: memory.KarmaBank(..calm.karma_bank, total_karma: 5.0),
    )
  let assert #(_, Ok(_)) =
    inheritance.passage(creator.new(), indebted, types.no_past, seed)

  // It stays out of the field instead of dying again every second.
  let plan = inheritance.plan(seed, 1, 600)
  let after =
    protocol.afterlife(
      plan,
      first_life(),
      protocol.healed,
      False,
      0,
      fn(calls, state) {
        case state.id {
          1 -> #(calls + 1, Error(Nil))
          _ -> #(
            calls,
            Ok(soul.init(
              state.id,
              types.VivaConfig(..types.default_config("next"), life_number: 2),
            )),
          )
        }
      },
    )
  assert after.gone == [1]
  assert after.early_lived == 7 * 600
  assert after.context == 1
}

/// The passage follows the supervisor: from the same soul, the same heir.
pub fn the_passage_is_the_one_of_the_supervisor_test() {
  let assert Ok(sup) = supervisor.start_without_telemetry()
  let id = supervisor.spawn_viva(sup)
  let assert Ok(member) = dict.get(supervisor.get_state(sup).souls, id)
  soul.set_context(member, glyph.new([70, 70, 70, 70]))
  list.each([stimulus.Threat, stimulus.Companionship], soul.feel(member, _, 0.8))
  let before = soul.get_state(member)
  let old = supervisor.get_state(sup).creator
  supervisor.kill_viva(sup, id)
  let after = supervisor.get_state(sup)
  let assert Ok(member) = dict.get(after.souls, id)
  let theirs = soul.get_state(member)
  process.send(sup, supervisor.Stop)

  let past = soul.heir(before, types.default_config("next")).past
  let assert #(creator, Ok(ours)) = inheritance.passage(old, before, past, seed)
  assert creator == after.creator
  assert ours.karma_bank == theirs.karma_bank
  assert ours.safety == theirs.safety
  assert ours.life_number == theirs.life_number
  assert ours.current_glyph == theirs.current_glyph
  assert ours.emotional == theirs.emotional
}

pub fn the_csv_names_every_contrast_test() {
  let runs = fn(change: Float) {
    use seed <- list.flat_map([1, 2, 3])
    use condition <- list.map(inheritance.conditions())
    let noise = int.to_float(seed) /. 1000.0
    let value = case condition.arm {
      Other -> 0.2 +. change +. noise
      _ -> 0.2
    }
    #(condition, Run(seed, protocol.healed, [#(inheritance.primary, value)]))
  }
  let rows = inheritance.rows(runs(0.1))
  // What only one arm has is not compared.
  let only_own =
    list.map(runs(0.0), fn(r) {
      case r.0.arm {
        Own -> #(r.0, Run(..r.1, metrics: [#("extra", 1.0), ..{ r.1 }.metrics]))
        _ -> r
      }
    })
    |> inheritance.rows
  assert list.contains(only_own, "same,own,extra,1.0,0.0")
  assert !list.any(only_own, string.contains(_, "-own,extra"))
  assert list.contains(rows, "same,other,early_hostile_share,0.302,5.8e-4")
  assert list.contains(
    rows,
    "swapped,other-own,early_hostile_share,0.102,5.8e-4",
  )
  assert list.length(rows) == 1 + 2 * { 5 + 8 }
  assert list.length(inheritance.seed_rows(runs(0.1))) == 1 + 3 * 10

  let verdict = fn(results) {
    let assert [_, same, _] = inheritance.equivalence_rows(results, 0.01)
    string.split(same, ",") |> list.last |> result.unwrap("")
  }
  assert verdict(runs(0.0)) == "equivalent"
  assert verdict(runs(0.1)) == "not-shown"
  // One missing pair is an error, not a smaller sample.
  assert verdict(list.drop(runs(0.0), 2)) == "missing-seed"
  let of = fn(seed) { [Run(seed, protocol.healed, [#("score", 1.0)])] }
  assert inheritance.differences(of(1), of(1), "score") == Ok([0.0])
  assert inheritance.differences(of(1), of(2), "score") == Error(Nil)

  // Differences of 0.001, 0.002 and 0.003: other minus own, low bound first.
  let assert [_, same, _] = inheritance.equivalence_rows(runs(0.0), 0.01)
  let assert ["same", "other-own", "early_hostile_share", "0.01", "3", ..values] =
    string.split(same, ",")
  let close = fn(value: #(Float, Float)) {
    float.loosely_equals(value.0, value.1, 1.0e-7)
  }
  assert list.filter_map(values, float.parse)
    |> list.zip([0.002, 5.773503e-4, 3.141461e-4, 0.0036858539])
    |> list.all(close)
}
