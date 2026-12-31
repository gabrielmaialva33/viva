import gleam/dict
import gleam/erlang/process
import gleam/list
import viva/infra/ablation
import viva/infra/cli
import viva/infra/supervisor
import viva/soul/soul

pub fn supervisor_spawn_preserves_imported_soul_test() {
  let assert Ok(member) = soul.start(2)
  let assert Ok(sup) =
    supervisor.start_with_souls(dict.from_list([#(2, member)]))
  let spawned = supervisor.spawn_viva(sup)
  let state = supervisor.get_state(sup)
  // Importing sparse IDs must not overwrite an existing registered soul.
  assert spawned == 3
  assert dict.size(state.souls) == 2
  assert dict.get(state.souls, 2) == Ok(member)
  process.send(sup, supervisor.Stop)
}

pub fn ablation_cli_accepts_space_separated_values_test() {
  assert cli.normalize_ablation_args([
      "ablation", "--souls", "50", "--ticks", "200", "--seed", "42",
    ])
    == ["ablation", "--souls=50", "--ticks=200", "--seed=42"]
  assert cli.normalize_ablation_args(["ablation", "--souls=5", "--seed", "-42"])
    == ["ablation", "--souls=5", "--seed=-42"]
  assert cli.normalize_ablation_args(["epic", "--ticks", "20"])
    == ["epic", "--ticks", "20"]
  assert cli.normalize_ablation_args(["ablation", "--souls", "--help"])
    == ["ablation", "--souls", "--help"]
}

pub fn ablation_report_shape_test() {
  let report = ablation.run(5, 20, 42)
  assert list.length(report.cases) == 2
  list.each(report.cases, fn(case_report) {
    assert list.length(case_report.mean_actor) == 20
    assert list.length(case_report.mean_sequential) == 20
    assert list.length(case_report.final_actor) == 5
    assert list.length(case_report.final_sequential) == 5
    assert case_report.verdict == "IDENTICAL"
    assert case_report.max_abs_diff == 0.0
  })
}
