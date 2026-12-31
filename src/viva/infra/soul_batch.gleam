//// Bounded fan-out/fan-in for soul queries.

import gleam/dict.{type Dict}
import gleam/erlang/process.{type Subject}
import gleam/int
import gleam/list
import viva/infra/telemetry/perf
import viva/soul/soul

/// Monotonic milliseconds, shared by all phases of one tick.
@internal
pub fn now() -> Int {
  perf.monotonic_time_us() / 1000
}

/// The coordinator sends every request (preserving its command ordering).
/// A disposable inbox owns the reply subjects, so late replies go to a dead
/// pid, never to the coordinator or a subsequent batch.
@internal
pub fn request(
  members: Dict(Int, Subject(soul.Message)),
  deadline: Int,
  send: fn(Subject(soul.Message), Subject(a)) -> Nil,
) -> Dict(Int, a) {
  case dict.size(members) {
    0 -> dict.new()
    _ -> {
      let ready = process.new_subject()
      let done = process.new_subject()
      let ids = dict.keys(members)
      let _ =
        process.spawn(fn() {
          let inboxes = list.map(ids, fn(id) { #(id, process.new_subject()) })
          let go = process.new_subject()
          process.send(ready, #(go, inboxes))
          process.receive_forever(go)
          let replies =
            list.fold(inboxes, dict.new(), fn(acc, pair) {
              let #(id, inbox) = pair
              // Once the deadline expires, still drain already available replies.
              case process.receive(inbox, int.max(0, deadline - now())) {
                Ok(reply) -> dict.insert(acc, id, reply)
                Error(_) -> acc
              }
            })
          process.send(done, replies)
        })
      let #(go, inboxes) = process.receive_forever(ready)
      list.each(inboxes, fn(pair) {
        case dict.get(members, pair.0) {
          Ok(member) -> send(member, pair.1)
          Error(_) -> Nil
        }
      })
      process.send(go, Nil)
      process.receive_forever(done)
    }
  }
}
