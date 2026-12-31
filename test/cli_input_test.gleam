//// `gleam run -- start` reads the console through Erlang's `io:get_line`,
//// which answers with bare text, `eof` or `{error, Reason}`.

import gleam/erlang/process
import viva/infra/cli
import viva/lifecycle/breath

type Reply

@external(erlang, "cli_input_ffi", "text")
fn text(line: String) -> Reply

@external(erlang, "cli_input_ffi", "charlist")
fn charlist(line: String) -> Reply

@external(erlang, "cli_input_ffi", "eof")
fn eof() -> Reply

@external(erlang, "cli_input_ffi", "failure")
fn failure() -> Reply

@external(erlang, "cli_input_ffi", "with_replies")
fn with_replies(replies: List(Reply), run: fn() -> Nil) -> Nil

/// Run the loop on scripted input and collect what it told the Breath.
fn messages_for(replies: List(Reply)) -> List(breath.BreathMsg) {
  let pulse = process.new_subject()
  with_replies(replies, fn() { cli.interactive_loop(pulse) })
  drain(pulse)
}

fn drain(pulse: process.Subject(breath.BreathMsg)) -> List(breath.BreathMsg) {
  case process.receive(pulse, 0) {
    Ok(msg) -> [msg, ..drain(pulse)]
    Error(Nil) -> []
  }
}

pub fn typed_line_teaches_until_exit_test() {
  assert messages_for([text("hello\n"), text("exit\n"), text("ignored\n")])
    == [breath.Teach("hello"), breath.Stop]
  assert messages_for([text("quit\n")]) == [breath.Stop]
}

/// Outside `gleam run` the device is not in binary mode and sends charlists.
pub fn charlist_line_teaches_test() {
  assert messages_for([charlist("olá 日本\n"), charlist("exit\n")])
    == [breath.Teach("olá 日本"), breath.Stop]
}

pub fn end_of_input_stops_breath_test() {
  assert messages_for([eof()]) == [breath.Stop]
  assert messages_for([text("last"), eof()])
    == [breath.Teach("last"), breath.Stop]
}

pub fn read_error_stops_breath_test() {
  assert messages_for([failure()]) == [breath.Stop]
}
