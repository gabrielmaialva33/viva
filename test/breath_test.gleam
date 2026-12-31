import gleam/erlang/process
import viva/lifecycle/breath

@external(erlang, "sys", "get_state")
fn breath_state(pid: process.Pid) -> breath.BreathState

/// Stopping the heartbeat must also stop the soul it created.
pub fn shutdown_stops_owned_soul_test() {
  let assert Ok(pulse) = breath.start()
  let assert Ok(pid) = process.subject_owner(pulse)
  let assert Ok(child) = process.subject_owner(breath_state(pid).soul)
  let down =
    process.new_selector()
    |> process.select_specific_monitor(process.monitor(child), fn(msg) { msg })
  breath.stop(pulse)
  let assert Ok(process.ProcessDown(reason: process.Normal, ..)) =
    process.selector_receive(down, 1000)
}
