//// The exact sends of one coordinator tick, read from the BEAM's own trace.

import gleam/dict
import gleam/dynamic.{type Dynamic}
import gleam/dynamic/decode
import gleam/erlang/atom
import gleam/erlang/process.{type Pid, type Subject}
import gleam/int
import gleam/list
import gleam/string
import viva/infra/supervisor
import viva/infra/telemetry/server
import viva/soul/soul
import viva/types

type Flag {
  Send
}

@external(erlang, "erlang", "trace")
fn trace(pid: Pid, on: Bool, flags: List(Flag)) -> Int

@external(erlang, "erlang", "suspend_process")
fn suspend(pid: Pid) -> Bool

fn owner(subject: Subject(a)) -> Pid {
  let assert Ok(pid) = process.subject_owner(subject)
  pid
}

fn member(state: supervisor.SupervisorState, id: Int) {
  let assert Ok(subject) = dict.get(state.souls, id)
  subject
}

/// The test process is the broadcaster, so nothing listens on a port.
fn start(souls: Int) {
  let broadcaster = process.new_subject()
  let assert Ok(sup) = supervisor.start_with_broadcaster(broadcaster)
  list.each(list.repeat(Nil, souls), fn(_) { supervisor.spawn_viva(sup) })
  #(sup, broadcaster)
}

fn tick(sup: Subject(supervisor.Message)) {
  supervisor.global_tick(sup, 0.1)
  supervisor.get_state(sup)
}

/// Trace messages are `{trace, Pid, send, Message, To}`. A subject wraps its
/// payload in `{Ref, Payload}`; the factory gets a plain `$gen_call`.
/// Other tests trace too, and what they leave in the mailbox is "other".
fn sent(from: Pid, souls: List(#(Pid, String))) -> decode.Decoder(String) {
  use pid <- decode.field(1, decode.dynamic)
  use event <- decode.field(2, atom.decoder())
  case pid == pid_to_dynamic(from) && event == atom.create("send") {
    True -> sent_message(souls)
    False -> decode.success("other")
  }
}

fn sent_message(souls: List(#(Pid, String))) -> decode.Decoder(String) {
  let name = decode.map(atom.decoder(), atom.to_string)
  let tag =
    decode.one_of(decode.at([3, 1, 0], name), [
      decode.at([3, 1], name),
      decode.at([3, 0], name),
      decode.success("other"),
    ])
  use tag <- decode.then(tag)
  use to <- decode.then(decode.at([4], decode.dynamic))
  let to = case list.find(souls, fn(pair) { pid_to_dynamic(pair.0) == to }) {
    Ok(#(_, label)) -> " " <> label
    Error(_) -> ""
  }
  case tag {
    "observe" -> {
      use checkpoint <- decode.then(decode.at([3, 1, 1], decode.bool))
      decode.success(tag <> to <> " " <> string.inspect(checkpoint))
    }
    _ -> decode.success(tag <> to)
  }
}

@external(erlang, "gleam_erlang_ffi", "identity")
fn pid_to_dynamic(pid: Pid) -> Dynamic

/// Everything a tick sends, up to the reply that proves it has finished.
fn sends_of_tick(sup, state: supervisor.SupervisorState) -> List(String) {
  let souls =
    dict.to_list(state.souls)
    |> list.map(fn(pair) { #(owner(pair.1), int.to_string(pair.0)) })
  let selector =
    process.new_selector()
    |> process.select_record(atom.create("trace"), 4, fn(message) {
      let assert Ok(entry) = decode.run(message, sent(owner(sup), souls))
      entry
    })
  assert trace(owner(sup), True, [Send]) == 1
  let _ = tick(sup)
  let entries = collect(selector, [])
  assert trace(owner(sup), False, [Send]) == 1
  entries
}

/// Left out: the go signal of each request batch, code loading and logging.
fn collect(selector, entries) {
  let assert Ok(entry) = process.selector_receive(selector, 2000)
  case entry {
    "supervisor_state" -> list.reverse(entries)
    "other" | "nil" | "code_call" | "io_request" -> collect(selector, entries)
    _ -> collect(selector, [entry, ..entries])
  }
}

fn before_tick(sup, count: Int) {
  list.each(list.repeat(Nil, count), fn(_) { tick(sup) })
  supervisor.get_state(sup)
}

/// The checkpoint is asked for on tick 16 alone. The bare "tick" is the vault's.
pub fn ordinary_and_checkpoint_ticks_send_in_order_test() {
  let #(sup, _) = start(2)
  let expected = fn(checkpoint) {
    [
      "tick 1",
      "tick 2",
      "get_snapshot 1",
      "get_snapshot 2",
      "resonate 1",
      "resonate 2",
      "observe 1 " <> checkpoint,
      "observe 2 " <> checkpoint,
      "tick",
      "broadcast",
      "get_body 1",
      "get_body 2",
      "update_world",
    ]
  }
  let state = before_tick(sup, 14)
  assert sends_of_tick(sup, state) == expected("False")
  assert sends_of_tick(sup, state) == expected("True")
  assert sends_of_tick(sup, state) == expected("False")
  assert supervisor.get_state(sup).tick == 17
  process.send(sup, supervisor.Stop)
}

/// Every death is finished before a silent soul is replaced, and telemetry
/// comes last, with the reborn souls but without the replaced one.
pub fn death_precedes_recovery_and_telemetry_test() {
  let #(sup, broadcaster) = start(3)
  let silent = member(supervisor.get_state(sup), 2)
  assert suspend(owner(silent))
  let state = before_tick(sup, 2)
  assert member(state, 2) == silent
  list.each([1, 3], fn(id) {
    soul.apply_delta(member(state, id), -5.0, 0.0, 0.0)
  })
  list.each(list.repeat(Nil, 4), fn(_) {
    let assert Ok(_) = process.receive(broadcaster, 1000)
  })

  assert sends_of_tick(sup, state)
    == [
      "tick 1", "tick 2", "tick 3", "get_snapshot 1", "get_snapshot 2",
      "get_snapshot 3", "resonate 1", "resonate 3", "observe 1 False",
      "observe 3 False", "tick", "get_state 1", "get_state 3", "save",
      "rebirth 1", "save", "rebirth 3", "last", "$gen_call", "get_snapshot 1",
      "get_snapshot 3", "broadcast", "get_body 1", "get_body 3", "update_world",
    ]

  let after = supervisor.get_state(sup)
  assert member(after, 1) == member(state, 1)
  assert member(after, 3) == member(state, 3)
  assert member(after, 2) != silent && !process.is_alive(owner(silent))
  let assert [
    types.Reborn(3, 2),
    types.BardoComplete(3, False),
    types.Died(3, ..),
    types.Reborn(1, 2),
    types.BardoComplete(1, False),
    types.Died(1, ..),
    ..prior
  ] = after.events
  assert prior == state.events
  let assert Ok(server.Broadcast(payload)) = process.receive(broadcaster, 1000)
  assert string.contains(payload, "\"tick\":2")
  assert string.contains(payload, "\"alive_count\":3")
  let assert Ok(server.UpdateWorld(world)) = process.receive(broadcaster, 1000)
  assert world.tick == 2 && dict.keys(world.bodies) == [1, 3]
  process.send(sup, supervisor.Stop)
}
