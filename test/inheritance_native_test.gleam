import gleam/int
import gleam/list
import gleam/result
import gleam/string
import viva/experiments/inheritance
import viva/experiments/inheritance_native as native
import viva/experiments/module_ablation as protocol
import viva_telemetry/log

const header = "viva_inheritance 1 7 1 600"

/// One value per arm, 0.5.
fn rows() -> List(String) {
  use condition <- list.map(inheritance.conditions())
  let world = inheritance.world(condition.swapped)
  "7,"
  <> world
  <> ","
  <> inheritance.name(condition.arm)
  <> ",mood,3fe0000000000000"
}

fn parse(header: String, rows: List(String), count: Int) {
  [header, ..list.append(rows, ["end " <> int.to_string(count), ""])]
  |> string.join("\n")
  |> native.parse(inheritance.plan(7, 1, 600))
}

pub fn a_complete_answer_becomes_the_runs_of_the_beam_test() {
  let assert Ok(results) = parse(header, rows(), 10)
  assert list.map(results, fn(r) { r.0 }) == inheritance.conditions()
  assert list.all(results, fn(r) {
    r.1 == protocol.Run(7, protocol.healed, [#("mood", 0.5)])
  })
}

/// The engine never fills a gap: a wrong answer is no answer.
pub fn a_wrong_answer_is_an_error_test() {
  let assert [first, second, ..rest] = rows()
  let wrong = fn(rows) {
    result.is_error(parse(header, rows, list.length(rows)))
  }
  // Another version, or another plan.
  assert result.is_error(parse("viva_inheritance 2 7 1 600", rows(), 10))
  assert result.is_error(parse("viva_inheritance 1 8 1 600", rows(), 10))
  // Cut short.
  assert result.is_error(parse(header, rows(), 11))
  assert result.is_error(native.parse("", inheritance.plan(7, 1, 600)))
  assert result.is_error(native.parse(header, inheritance.plan(7, 1, 600)))
  assert result.is_error(native.parse(
    string.join([header, ..rows()], "\n"),
    inheritance.plan(7, 1, 600),
  ))
  // An arm that is missing, repeated or out of place.
  assert wrong([first, ..rest])
  assert wrong([first, second, first, ..rest])
  assert wrong([second, first, ..rest])
  // A value that is not a number.
  assert wrong(["7,same,empty,mood,7ff8000000000000", second, ..rest])
  assert wrong(["7,same,empty,mood,0.5", second, ..rest])
  assert wrong(["7,same,empty,mood", second, ..rest])
}

pub fn a_missing_or_failing_program_is_an_error_test() {
  let plan = inheritance.plan(7, 1, 600)
  let assert Error(why) = native.simulate("no/such/program", plan)
  assert string.contains(why, "make native-inheritance")
  let assert Error(why) = native.simulate("/bin/false", plan)
  assert string.contains(why, "status 1")
  assert result.is_error(native.simulate("/bin/true", plan))
}

pub fn the_program_only_knows_one_plan_test() {
  let harsh = protocol.Plan(..inheritance.plan(7, 1, 600), harm_chance: 0.9)
  assert result.is_error(native.simulate("/bin/true", harsh))
}

/// Skipped without the program, like the tests of the NIFs. The complete
/// comparison is `site/kernel/test/inheritance.sh`.
pub fn both_engines_give_the_same_runs_test() {
  let plan = inheritance.plan(77, 1, 600)
  case is_regular(native.default_program) {
    True -> {
      assert native.simulate(native.default_program, plan)
        == Ok(inheritance.simulate(plan))
    }
    False ->
      log.warning("skipped: " <> native.default_program <> " not built", [])
  }
}

@external(erlang, "filelib", "is_regular")
fn is_regular(path: String) -> Bool
