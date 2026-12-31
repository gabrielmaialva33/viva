//// Fault injection using real BEAM processes, not simulated exit messages.

import gleam/dict
import gleam/erlang/process.{type Pid, type Subject}
import gleam/list
import gleam/otp/static_supervisor as tree
import gleam/string
import viva/infra/supervisor
import viva/infra/telemetry/perf
import viva/soul/soul
import viva/types

@external(erlang, "erlang", "suspend_process")
fn suspend(pid: Pid) -> Bool

@external(erlang, "erlang", "resume_process")
fn resume(pid: Pid) -> Bool

type Field {
  Links
}

@external(erlang, "erlang", "process_info")
fn links(pid: Pid, field: Field) -> #(Field, List(Pid))

fn owner(subject: Subject(a)) -> Pid {
  let assert Ok(pid) = process.subject_owner(subject)
  pid
}

fn member(state: supervisor.SupervisorState, id: Int) {
  let assert Ok(subject) = dict.get(state.souls, id)
  subject
}

fn until(deadline: Int, ready: fn() -> Bool) {
  case ready() {
    True -> Nil
    False -> {
      assert perf.monotonic_time_us() < deadline
      let _ = process.receive(process.new_subject(), 2)
      until(deadline, ready)
    }
  }
}

fn eventually(ready: fn() -> Bool) {
  until(perf.monotonic_time_us() + 2_000_000, ready)
}

fn start_pair() {
  let assert Ok(sup) = supervisor.start_without_telemetry()
  let _ = supervisor.spawn_viva(sup)
  let _ = supervisor.spawn_viva(sup)
  #(sup, supervisor.get_state(sup))
}

fn tick(sup: Subject(supervisor.Message)) {
  supervisor.global_tick(sup, 0.1)
  supervisor.get_state(sup)
}

fn replacement(sup, id, old) {
  eventually(fn() { member(supervisor.get_state(sup), id) != old })
  member(supervisor.get_state(sup), id)
}

/// Roll back two ticks, not the whole life, including the post-resonance PAD.
pub fn killed_soul_resumes_checkpoint_test() {
  let #(sup, initial) = start_pair()
  let first = member(initial, 1)
  let sibling = member(initial, 2)
  list.each(list.repeat(Nil, 16), fn(_) { tick(sup) })
  let checkpoint = soul.get_state(first)
  let _ = tick(sup)
  let _ = tick(sup)
  process.kill(owner(first))
  let revived = replacement(sup, 1, first)
  assert soul.get_state(revived) == checkpoint
  let state = tick(sup)
  assert member(state, 2) == sibling && soul.get_snapshot(sibling).tick == 19
  assert state.creator.life_registry == initial.creator.life_registry
  assert state.events == initial.events
  assert string.contains(supervisor.get_stats(sup), "recoveries=1")
  process.send(sup, supervisor.Stop)
}

/// All stalled members share one budget; one timely tick resets the strike count.
pub fn stalled_souls_do_not_block_siblings_test() {
  let #(sup, initial) = start_pair()
  let first = member(initial, 1)
  let sibling = member(initial, 2)
  let stalled =
    list.map(list.repeat(Nil, 6), fn(_) { supervisor.spawn_viva(sup) })
  let before = supervisor.get_state(sup)
  list.each(stalled, fn(id) { suspend(owner(member(before, id))) })
  assert suspend(owner(first))
  let started = perf.monotonic_time_us()
  assert tick(sup).tick == 1
  assert perf.monotonic_time_us() - started < 900_000
  assert resume(owner(first))
  assert tick(sup).tick == 2
  assert suspend(owner(first))
  let _ = tick(sup)
  let state = tick(sup)
  assert member(state, 1) == first
  list.each(stalled, fn(id) {
    assert member(state, id) != member(before, id)
    assert !process.is_alive(owner(member(before, id)))
  })
  let _ = tick(sup)
  let fresh = replacement(sup, 1, first)
  assert soul.get_snapshot(fresh).life_number == 1
  assert soul.get_snapshot(sibling).tick == 5
  assert supervisor.get_state(sup).events == before.events
  process.send(sup, supervisor.Stop)
}

/// Only the fourth crash in a burst goes through bardo, exactly once.
pub fn crash_loop_uses_normal_death_test() {
  let #(sup, initial) = start_pair()
  let last =
    list.fold([1, 2, 3, 4], member(initial, 1), fn(current, _) {
      process.kill(owner(current))
      replacement(sup, 1, current)
    })
  let state = supervisor.get_state(sup)
  assert soul.get_snapshot(last).life_number == 2
  let assert [
    types.Reborn(1, 2),
    types.BardoComplete(1, False),
    types.Died(1, ..),
    ..prior
  ] = state.events
  assert prior == initial.events
  process.kill(owner(last))
  let revived = replacement(sup, 1, last)
  assert soul.get_snapshot(revived).life_number == 2
  process.send(sup, supervisor.Stop)
}

/// The original name must still work, even if a DOWN was lost with its owner.
pub fn coordinator_restart_rebuilds_monitors_test() {
  let #(sup, _) = start_pair()
  let previous = tick(sup)
  let coordinator = owner(sup)
  let first = member(previous, 1)
  let sibling = member(previous, 2)
  assert suspend(coordinator)
  process.kill(owner(first))
  eventually(fn() { !process.is_alive(owner(first)) })
  process.kill(coordinator)
  eventually(fn() {
    case process.subject_owner(sup) {
      Ok(pid) -> pid != coordinator
      Error(_) -> False
    }
  })
  let state = supervisor.get_state(sup)
  assert state.tick == 1 && state.events == previous.events
  assert member(state, 1) != first && member(state, 2) == sibling
  assert supervisor.spawn_viva(sup) == 3
  assert tick(sup).tick == 2
  process.kill(owner(sibling))
  let _ = replacement(sup, 2, sibling)
  process.send(sup, supervisor.Stop)
}

/// Imported actors keep their handles without retaining a fatal caller link.
pub fn imported_soul_is_adopted_test() {
  let assert Ok(imported) = soul.start(9)
  let assert Ok(sup) =
    supervisor.start_with_souls(dict.from_list([#(9, imported)]))
  assert member(supervisor.get_state(sup), 9) == imported
  process.kill(owner(imported))
  let fresh = replacement(sup, 9, imported)
  assert soul.get_snapshot(fresh).id == 9
  assert supervisor.get_state(sup).events == []
  process.send(sup, supervisor.Stop)
}

fn processes(sup, state) {
  let assert #(Links, [root]) = links(owner(sup), Links)
  let #(Links, children) = links(root, Links)
  assert list.length(children) == 3
  let first = owner(member(state, 1))
  let second = owner(member(state, 2))
  let assert #(Links, [factory]) = links(first, Links)
  assert list.contains(children, factory) && factory != owner(sup)
  [root, first, second, ..children]
}

fn gone(pids) {
  eventually(fn() { !list.any(pids, process.is_alive) })
}

/// Auto-shutdown must not propagate the tree's shutdown exit to its caller.
pub fn stop_spares_caller_test() {
  let #(sup, state) = start_pair()
  let pids = processes(sup, state)
  process.send(sup, supervisor.Stop)
  gone(pids)
  assert process.subject_owner(sup) == Error(Nil)
  assert process.is_alive(process.self())
}

/// An embedding application's parent survives Stop and does not respawn us.
pub fn embedded_tree_stops_without_restart_test() {
  let name = process.new_name("embedded")
  let assert Ok(parent) =
    tree.new(tree.OneForOne)
    |> tree.add(supervisor.supervised(name))
    |> tree.start
  process.unlink(parent.pid)
  let sup = process.named_subject(name)
  let _ = supervisor.spawn_viva(sup)
  let pid = owner(member(supervisor.get_state(sup), 1))
  let assert #(Links, [root]) = links(owner(sup), Links)
  process.send(sup, supervisor.Stop)
  gone([pid, root])
  assert process.is_alive(parent.pid)
  assert process.subject_owner(sup) == Error(Nil)
  process.kill(parent.pid)
}

/// A normal caller return matters too: a plain process link ignores it.
pub fn caller_exit_tears_down_tree_test() {
  list.each([False, True], fn(kill) {
    let ready = process.new_subject()
    let caller =
      process.spawn_unlinked(fn() {
        let #(sup, state) = start_pair()
        process.send(ready, processes(sup, state))
        case kill {
          True -> process.sleep_forever()
          False -> Nil
        }
      })
    let assert Ok(pids) = process.receive(ready, 2000)
    case kill {
      True -> process.kill(caller)
      False -> Nil
    }
    gone([caller, ..pids])
  })
}

/// Recent events stay newest-first, while stats count the full history.
pub fn bounded_event_window_test() {
  let #(sup, _) = start_pair()
  list.each(list.repeat(Nil, 100), fn(_) {
    supervisor.kill_viva(sup, 1)
    let _ = supervisor.get_state(sup)
  })
  let state = supervisor.get_state(sup)
  assert list.length(state.events) == 256
  let assert [types.Reborn(1, 101), ..] = state.events
  assert string.contains(supervisor.get_stats(sup), "302 events")
  process.send(sup, supervisor.Stop)
}
