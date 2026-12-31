//// Manual program: the complete state and random streams of the inheritance
//// experiment at its turning points, in the format of `site/kernel/src/trace.rs`.
//// `site/kernel/test/inheritance.sh` compares the two, line by line.
////
////     gleam run -m inheritance_trace -- <first seed> <seeds> <seconds>

import argv
import gleam/bit_array
import gleam/int
import gleam/io
import gleam/list
import gleam/option.{None, Some}
import gleam/result
import gleam/string
import viva/embodied/embodiment
import viva/experiments/inheritance.{type Condition}
import viva/experiments/module_ablation.{type Dweller, type Plan} as protocol
import viva/lifecycle/creator
import viva/memory/memory.{type GlyphMemory}
import viva/memory/safety.{type Place}
import viva/soul/soul.{type SoulState}
import viva/types.{type Past}
import viva/utils/range
import viva_emotion/pad.{type Pad}
import viva_glyph/glyph.{type Glyph}
import viva_math/random.{type Seed}

pub fn main() -> Nil {
  let assert Ok([first, seeds, seconds]) =
    list.try_map(argv.load().arguments, int.parse)
  range.range_inclusive(first, first + seeds - 1)
  |> protocol.in_parallel(fn(seed) {
    trace(inheritance.plan(seed, 1, seconds), seed)
  })
  |> list.each(io.println)
}

fn trace(plan: Plan, seed: Int) -> String {
  let first = protocol.first_life(plan, seed)
  [
    "seed " <> int.to_string(seed) <> " " <> int.to_string(plan.field_seconds),
    ..list.append(
      list.flat_map(first, field(_, "first")),
      list.flat_map(inheritance.conditions(), second(plan, first, _, seed)),
    )
  ]
  |> string.join("\n")
}

/// `inheritance.second_life`, writing down what goes in and out of the bardo.
fn second(
  plan: Plan,
  first: List(Dweller),
  condition: Condition,
  seed: Int,
) -> List(String) {
  let group = list.map(first, fn(d) { d.state })
  let pasts = inheritance.bequests(group, condition.arm, seed)
  let after =
    protocol.afterlife(
      plan,
      first,
      protocol.healed,
      condition.swapped,
      #(creator.new(), []),
      fn(context, state) {
        let assert Ok(past) = list.drop(pasts, state.id - 1) |> list.first
        let #(creator, outcome) =
          inheritance.passage(context.0, state, past, seed)
        let birth = case outcome {
          Ok(next) -> soul_line("birth", next, True)
          Error(Nil) -> "liberated"
        }
        let lines = [birth, soul_line("death", state, False), ..context.1]
        #(#(creator, lines), outcome)
      },
    )
  // What lets the kernel leave the Creator out.
  assert { after.context.0 }.akashic_glyphs == []
  let name = inheritance.name(condition.arm)
  let world = inheritance.world(condition.swapped)
  list.flatten([
    ["condition " <> world <> " " <> name],
    list.map(pasts, past_line),
    list.reverse(after.context.1),
    list.flat_map(after.dwellers, fn(d) {
      case d.dead {
        True -> ["gone " <> int.to_string(d.state.id)]
        False -> field(d, "second")
      }
    }),
  ])
}

fn field(d: Dweller, point: String) -> List(String) {
  let line = [
    ["field", int.to_string(d.state.id), int.to_string(d.place)],
    [bit(d.dead), bit(d.harmed_here), bits(d.habit), bits(d.mood)],
    stream(d.world),
  ]
  [words(line), soul_line(point, d.state, False)]
}

/// `newborn`: before she enters her first place.
fn soul_line(point: String, state: SoulState, newborn: Bool) -> String {
  let bank = state.karma_bank
  let body = state.body
  let made = list.length(memory.own(bank))
  // What lets the kernel count memories instead of adding karma.
  assert { made == 0 } == { bank.total_karma <. 0.1 }
  let place = [
    [bit(body.food_supply == 1.0), place_of(state.context_glyph)],
    case state.recollection {
      None -> ["none"]
      Some(r) ->
        list.flatten([
          pad_bits(r.feeling),
          [bits(r.confidence)],
          pad_bits(r.pain.feeling),
          [bits(r.pain.weight)],
          pad_bits(r.other.feeling),
          [bits(r.other.weight)],
        ])
    },
  ]
  words([
    [point, int.to_string(state.id), int.to_string(state.life_number)],
    pad_bits(state.emotional.pad),
    list.map([body.energy, body.satiety, body.rest, body.stress], bits),
    [
      case body.activity {
        embodiment.Awake -> "awake"
        embodiment.Foraging -> "foraging"
        embodiment.Sleeping -> "sleeping"
      },
    ],
    stream(state.noise_seed),
    [int.to_string(made), bit(bank.clear_light_proximity >. 0.9)],
    [bits(bank.clock)],
    places(state.safety.places),
    list.flat_map(bank.memories, memory_words),
    ..case newborn {
      True -> []
      False -> place
    }
  ])
}

fn past_line(past: Past) -> String {
  words([
    ["past"],
    places(past.places),
    list.flat_map(past.memories, memory_words),
  ])
}

/// The four places of the field, visited or not. The neutral one is never lived.
fn places(known: List(Place)) -> List(String) {
  use place <- list.flat_map([0, 1, 2, 3])
  let place =
    list.find(known, fn(p) { place_of(p.context) == int.to_string(place) })
    |> result.unwrap(safety.Place(glyph.neutral(), 0.0, 0, 0.0))
  [
    int.to_string(place.harms),
    bits(place.exposure),
    bits(place.exposure_at_harm),
  ]
}

fn memory_words(m: GlyphMemory) -> List(String) {
  let felt = list.take(m.glyph.tokens, 3) |> list.map(int.to_string)
  [
    list.append(felt, [place_of(m.context_glyph), bit(m.painful)])
      |> string.join(","),
    bits(m.felt_at),
  ]
}

/// The inverse of the context that `module_ablation` gives to each place.
fn place_of(context: Glyph) -> String {
  case context.tokens {
    [10, 10, 10, 10] -> "0"
    [70, 70, 70, 70] -> "1"
    [130, 130, 130, 130] -> "2"
    [190, 190, 190, 190] -> "3"
    _ -> "elsewhere"
  }
}

fn pad_bits(pad: Pad) -> List(String) {
  list.map([pad.pleasure, pad.arousal, pad.dominance], bits)
}

fn bits(value: Float) -> String {
  bit_array.base16_encode(<<value:float>>) |> string.lowercase
}

fn bit(value: Bool) -> String {
  case value {
    True -> "1"
    False -> "0"
  }
}

fn words(parts: List(List(String))) -> String {
  string.join(list.flatten(parts), " ")
}

/// The two words of an exsss state, an improper list in OTP.
type Words

@external(erlang, "rand", "export_seed_s")
fn export(seed: Seed) -> #(a, Words)

@external(erlang, "erlang", "hd")
fn head(words: Words) -> Int

@external(erlang, "erlang", "tl")
fn tail(words: Words) -> Int

fn stream(seed: Seed) -> List(String) {
  let state = export(seed).1
  [int.to_string(head(state)), int.to_string(tail(state))]
}
