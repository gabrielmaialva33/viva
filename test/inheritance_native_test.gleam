import gleam/int
import gleam/list
import gleam/result
import gleam/string
import viva/experiments/inheritance
import viva/experiments/inheritance_native as native
import viva/experiments/module_ablation as protocol
import viva_telemetry/log

const header = "viva_inheritance 1 7 1 600"

/// The rows of one arm: every metric is 0.5.
fn arm(world: String, arm: String, metrics: List(String)) -> List(String) {
  use metric <- list.map(metrics)
  string.join(["7", world, arm, metric, "3fe0000000000000"], ",")
}

/// One list of rows per arm.
fn arms() -> List(List(String)) {
  use condition <- list.map(inheritance.conditions())
  let world = inheritance.world(condition.swapped)
  arm(world, inheritance.name(condition.arm), native.metrics)
}

fn parse(header: String, rows: List(String), count: Int) {
  [header, ..list.append(rows, ["end " <> int.to_string(count), ""])]
  |> string.join("\n")
  |> native.parse(inheritance.plan(7, 1, 600))
}

pub fn a_complete_answer_becomes_the_runs_of_the_beam_test() {
  let assert Ok(results) = parse(header, list.flatten(arms()), 100)
  assert list.map(results, fn(r) { r.0 }) == inheritance.conditions()
  let metrics = list.map(native.metrics, fn(name) { #(name, 0.5) })
  assert list.all(results, fn(r) {
    r.1 == protocol.Run(7, protocol.healed, metrics)
  })
}

/// The engine never fills a gap: a wrong answer is no answer.
pub fn a_wrong_answer_is_an_error_test() {
  let rows = list.flatten(arms())
  let assert [first, second, ..rest] = arms()
  let error = fn(arms) {
    let rows = list.flatten(arms)
    let assert Error(why) = parse(header, rows, list.length(rows))
    why
  }
  // Another version, or another plan.
  assert result.is_error(parse("viva_inheritance 2 7 1 600", rows, 100))
  assert result.is_error(parse("viva_inheritance 1 8 1 600", rows, 100))
  // Cut short.
  assert result.is_error(parse(header, rows, 101))
  assert result.is_error(native.parse("", inheritance.plan(7, 1, 600)))
  assert result.is_error(native.parse(header, inheritance.plan(7, 1, 600)))
  assert result.is_error(native.parse(
    string.join([header, ..rows], "\n"),
    inheritance.plan(7, 1, 600),
  ))
  // An arm that is missing, repeated or out of place.
  assert string.contains(error([first, ..rest]), "skipped")
  assert string.contains(error([first, second, first, ..rest]), "skipped")
  assert string.contains(error([second, first, ..rest]), "in order")
  // A metric that is missing, or that belongs to another arm.
  let odd = fn(metrics) {
    error([arm("same", "empty", metrics), second, ..rest])
  }
  assert string.contains(odd(list.drop(native.metrics, 1)), "other metrics")
  assert string.contains(
    odd(list.append(native.metrics, ["moved_memories"])),
    "other metrics",
  )
  // A value that is not a number.
  let bad = fn(row) { error([[row], ..arms()]) }
  assert string.contains(bad("7,same,empty,mood,7ff8000000000000"), "invalid")
  assert string.contains(bad("7,same,empty,mood,0.5"), "invalid")
  assert string.contains(bad("7,same,empty,mood"), "invalid")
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
  let assert Error(why) = native.simulate("/bin/true", harsh)
  assert string.contains(why, "only runs the plan")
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
