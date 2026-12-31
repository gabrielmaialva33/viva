//// CPU and scheduler usage must be measured, or reported as unavailable.

import gleam/erlang/process
import gleam/json
import viva/infra/telemetry/perf
import viva/infra/telemetry/system

fn spin(n: Int) -> Nil {
  spin(n + 1)
}

/// Keep one scheduler busy while measuring, so a real reading is never zero.
fn under_load(measure: fn() -> a) -> a {
  let pid = process.spawn(fn() { spin(0) })
  let measured = measure()
  process.unlink(pid)
  process.kill(pid)
  measured
}

pub fn cpu_usage_is_measured_test() {
  let cpu = under_load(system.get_cpu)
  assert cpu.cores > 0
  assert cpu.usage_percent >. 0.0 && cpu.usage_percent <=. 100.0
}

/// 100 ticks pass: 20 idle, 5 in iowait. Guest time is already inside user.
pub fn cpu_usage_counts_busy_ticks_test() {
  let before = "cpu  100 0 50 800 50 0 0 0 90 0\ncpu0 1 1 1 1 1 1 1 1 1 1\n"
  let after = "cpu  160 0 60 820 55 2 3 0 140 0\ncpu0 1 1 1 1 1 1 1 1 1 1\n"
  assert system.cpu_usage_between(before, after) == Ok(75.0)
}

pub fn cpu_usage_needs_two_valid_readings_test() {
  let reading = "cpu  100 0 50 800 50 0 0 0 0 0\n"
  assert system.cpu_usage_between(reading, reading) == Error(Nil)
  assert system.cpu_usage_between("", reading) == Error(Nil)
  assert system.cpu_usage_between(reading, "cpu  a b c d e\n") == Error(Nil)
}

pub fn unavailable_cpu_is_null_not_zero_test() {
  let encode = fn(usage) {
    system.CpuMetrics(usage_percent: usage, cores: 4)
    |> system.cpu_to_json
    |> json.to_string
  }
  assert encode(system.cpu_unavailable)
    == "{\"usage_percent\":null,\"cores\":4}"
  assert encode(0.0) == "{\"usage_percent\":0.0,\"cores\":4}"
}

pub fn scheduler_usage_is_measured_test() {
  let usage = under_load(perf.get_scheduler_usage)
  assert usage >. 0.0 && usage <=. 1.0
}
