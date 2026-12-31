//// The inheritance experiment on the Rust copy of the soul (`site/kernel`),
//// as a separate program. `inheritance.simulate` on the BEAM is the reference
//// and the default: this one is only used when asked for by name, and any
//// problem is an error, never a return to the BEAM.
////
//// The program sends each value as its 64 bits. Statistics and CSV are the
//// same code for both engines.

import gleam/bit_array
import gleam/bool
import gleam/int
import gleam/list
import gleam/result
import gleam/string
import viva/experiments/inheritance.{type Condition, Condition}
import viva/experiments/module_ablation.{type Plan, type Run, Run} as protocol
import viva/utils/range

/// Where `make native-inheritance` leaves the program, from the root of the
/// repository.
pub const default_program = "priv/native/viva_inheritance"

/// What `default_program` is built from.
const sources = [
  "site/kernel/src/*.rs", "native/viva_inheritance/src/*.rs",
  "native/viva_inheritance/Cargo.*",
]

/// What every run reports, in order. A shuffle that had something to move adds
/// `moved_memories`.
@internal
pub const metrics = [
  "early_hostile_share", "early_harms_per_hour", "hostile_share",
  "late_hostile_share", "harms_per_hour", "deaths_per_hour", "mood",
  "early_deaths", "liberated", "inherited_memories",
]

/// Changes with the format of the output, in `main.rs` of the program too.
const protocol_version = "1"

@external(erlang, "viva_engine_ffi", "run")
fn execute(
  program: String,
  args: List(String),
) -> Result(#(Int, String), String)

@external(erlang, "viva_engine_ffi", "is_stale")
fn is_stale(program: String, sources: List(String)) -> Bool

/// Every seed in every condition, in the same order as on the BEAM.
pub fn simulate(
  program: String,
  plan: Plan,
) -> Result(List(#(Condition, Run)), String) {
  // The program knows only the plan of the experiment.
  use <- bool.guard(
    plan != inheritance.plan(plan.first_seed, plan.seeds, plan.field_seconds),
    Error("the native engine only runs the plan of the inheritance experiment"),
  )
  // An old program would answer with the numbers of an old soul.
  use <- bool.guard(
    program == default_program && is_stale(program, sources),
    Error(program <> " is older than its source. Run: make native-inheritance"),
  )
  let args = [
    "--first-seed=" <> int.to_string(plan.first_seed),
    "--seeds=" <> int.to_string(plan.seeds),
    "--seconds=" <> int.to_string(plan.field_seconds),
  ]
  case execute(program, args) {
    Error(why) ->
      Error(
        "cannot start "
        <> program
        <> " ("
        <> why
        <> "). Build it with: make native-inheritance",
      )
    Ok(#(0, output)) -> parse(output, plan)
    Ok(#(status, _)) ->
      Error(program <> " stopped with status " <> int.to_string(status))
  }
}

/// Read the output of the program. Anything missing, repeated or out of order
/// is an error.
@internal
pub fn parse(
  output: String,
  plan: Plan,
) -> Result(List(#(Condition, Run)), String) {
  let header =
    [
      protocol_version,
      ..list.map(
        [plan.first_seed, plan.seeds, plan.field_seconds],
        int.to_string,
      )
    ]
    |> list.prepend("viva_inheritance")
    |> string.join(" ")
  use lines <- result.try(case string.split(output, "\n") {
    [first, ..lines] if first == header -> Ok(lines)
    _ -> Error("the native engine did not answer with: " <> header)
  })
  let #(rows, ending) = list.split(lines, list.length(lines) - 2)
  use <- bool.guard(
    ending != ["end " <> int.to_string(list.length(rows)), ""],
    Error("the output of the native engine is incomplete"),
  )
  use rows <- result.try(list.try_map(rows, parse_row))
  let runs = list.chunk(rows, fn(row) { row.0 })
  let expected = {
    use seed <- list.flat_map(range.range_inclusive(
      plan.first_seed,
      plan.first_seed + plan.seeds - 1,
    ))
    use condition <- list.map(inheritance.conditions())
    #(seed, condition)
  }
  use pairs <- result.try(
    list.strict_zip(expected, runs)
    |> result.replace_error("the native engine skipped or repeated a run"),
  )
  use #(#(seed, condition), rows) <- list.try_map(pairs)
  let Condition(swapped, arm) = condition
  let key =
    [int.to_string(seed), inheritance.world(swapped), inheritance.name(arm)]
    |> string.join(",")
  let #(keys, values) = list.unzip(rows)
  let names = list.map(values, fn(v) { v.0 })
  let complete =
    names == metrics
    || arm == inheritance.Shuffled
    && names == list.append(metrics, ["moved_memories"])
  case list.first(keys) == Ok(key), complete {
    True, True -> Ok(#(condition, Run(seed, protocol.healed, values)))
    False, _ -> Error("the native engine did not answer in order at " <> key)
    True, False -> Error("the native engine sent other metrics for " <> key)
  }
}

/// `seed,world,arm`, then the metric and its value.
fn parse_row(row: String) -> Result(#(String, #(String, Float)), String) {
  let invalid = Error("the native engine sent an invalid row: " <> row)
  case string.split(row, ",") {
    [seed, world, arm, metric, bits] ->
      case bit_array.base16_decode(bits) {
        Ok(<<value:float>>) ->
          Ok(#(string.join([seed, world, arm], ","), #(metric, value)))
        _ -> invalid
      }
    _ -> invalid
  }
}
