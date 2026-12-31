//// VIVA-Link Port Manager - OTP Actor for serial communication
////
//// Manages the Erlang Port that bridges to the Arduino body.
//// Uses Subject/Selector pattern from gleam_otp 1.0+

import gleam/bit_array
import gleam/dynamic.{type Dynamic}
import gleam/erlang/process.{type Subject}
import gleam/list
import gleam/option.{type Option, None, Some}
import gleam/otp/actor
import viva/infra/hardware/cobs
import viva/infra/hardware/packet.{type Packet}
import viva_telemetry/log

// ============================================================================
// Types
// ============================================================================

/// Messages the Port Manager can receive
pub type Message {
  // External API
  Send(packet: Packet)
  Subscribe(subject: Subject(Packet))
  Unsubscribe(subject: Subject(Packet))
  GetStats(reply: Subject(Stats))
  Shutdown

  // Internal (from Erlang Port)
  PortData(data: BitArray)
  PortClosed
  HeartbeatTick
}

/// Port Manager state
pub type State {
  State(
    port: Option(Port),
    device: String,
    baud: Int,
    buffer: BitArray,
    seq: Int,
    subscribers: List(Subject(Packet)),
    stats: Stats,
  )
}

/// Statistics
pub type Stats {
  Stats(
    packets_sent: Int,
    packets_received: Int,
    crc_errors: Int,
    reconnects: Int,
  )
}

/// Opaque Erlang port type
pub type Port

type Event {
  Command(Message)
  Data(Port, BitArray)
  Closed(Port)
  Ignore
}

// ============================================================================
// Public API
// ============================================================================

/// Start the port manager actor
pub fn start(
  device: String,
  baud: Int,
) -> Result(Subject(Message), actor.StartError) {
  let state =
    State(
      port: None,
      device: device,
      baud: baud,
      buffer: <<>>,
      seq: 0,
      subscribers: [],
      stats: Stats(0, 0, 0, 0),
    )

  let parent = process.self()
  let builder =
    actor.new_with_initialiser(2000, fn(_) {
      let subject = process.new_subject()
      process.trap_exits(True)
      let port = case open_serial_port(device, baud) {
        Ok(port) -> Some(port)
        Error(_) -> None
      }
      let selector =
        process.new_selector()
        |> process.select_map(subject, Command)
        |> process.select_other(fn(message) { port_event(parent, message) })
      actor.initialised(State(..state, port: port))
      |> actor.selecting(selector)
      |> actor.returning(subject)
      |> Ok
    })
    |> actor.on_message(handle_event)

  case actor.start(builder) {
    Ok(started) -> Ok(started.data)
    Error(e) -> Error(e)
  }
}

/// Send a packet to the Arduino body
pub fn send(manager: Subject(Message), pkt: Packet) -> Nil {
  process.send(manager, Send(pkt))
}

/// Subscribe to receive packets from Arduino
pub fn subscribe(
  manager: Subject(Message),
  subscriber: Subject(Packet),
) -> Nil {
  process.send(manager, Subscribe(subscriber))
}

/// Unsubscribe from packets
pub fn unsubscribe(
  manager: Subject(Message),
  subscriber: Subject(Packet),
) -> Nil {
  process.send(manager, Unsubscribe(subscriber))
}

/// Get current statistics (synchronous)
pub fn get_stats(manager: Subject(Message)) -> Stats {
  process.call(manager, 1000, fn(reply) { GetStats(reply) })
}

/// Gracefully shutdown
pub fn shutdown(manager: Subject(Message)) -> Nil {
  process.send(manager, Shutdown)
}

// ============================================================================
// Actor Implementation
// ============================================================================

fn handle_event(state: State, event: Event) -> actor.Next(State, Event) {
  case event {
    Command(message) -> handle_message(state, message)
    Data(port, data) if state.port == Some(port) ->
      handle_message(state, PortData(data))
    Closed(port) if state.port == Some(port) -> handle_message(state, PortClosed)
    Ignore | Data(_, _) | Closed(_) -> actor.continue(state)
  }
}

fn handle_message(state: State, message: Message) -> actor.Next(State, Event) {
  case message {
    // Send packet to Arduino
    Send(pkt) -> {
      case state.port {
        Some(port) -> {
          case transmit(port, pkt) {
            True -> {
              let new_stats =
                Stats(..state.stats, packets_sent: state.stats.packets_sent + 1)
              actor.continue(State(..state, stats: new_stats))
            }
            False -> actor.continue(state)
          }
        }
        None -> actor.continue(state)
      }
    }

    // Subscribe to packets
    Subscribe(subject) -> {
      let new_subs = [subject, ..state.subscribers]
      actor.continue(State(..state, subscribers: new_subs))
    }

    // Unsubscribe
    Unsubscribe(subject) -> {
      let new_subs = list.filter(state.subscribers, fn(s) { s != subject })
      actor.continue(State(..state, subscribers: new_subs))
    }

    // Get stats
    GetStats(reply) -> {
      process.send(reply, state.stats)
      actor.continue(state)
    }

    // Data from Arduino
    PortData(data) -> {
      let new_buffer = bit_array.append(state.buffer, data)
      let #(remaining, frames) = cobs.extract_frames(new_buffer)

      // Decode and dispatch each frame
      let new_stats =
        list.fold(frames, state.stats, fn(stats, frame) {
          case packet.decode(frame) {
            Ok(pkt) -> {
              // Broadcast to all subscribers
              list.each(state.subscribers, fn(sub) { process.send(sub, pkt) })
              Stats(..stats, packets_received: stats.packets_received + 1)
            }
            Error(_) -> {
              Stats(..stats, crc_errors: stats.crc_errors + 1)
            }
          }
        })

      actor.continue(State(..state, buffer: remaining, stats: new_stats))
    }

    // Port closed unexpectedly
    PortClosed -> {
      close(state.port)
      let disconnected = State(..state, port: None, buffer: <<>>)
      log.warning("Port closed, attempting reconnect...", [])
      case reconnect(disconnected) {
        Ok(new_state) -> actor.continue(new_state)
        Error(_) -> actor.continue(disconnected)
      }
    }

    // Heartbeat tick
    HeartbeatTick -> {
      case state.port {
        Some(port) -> {
          case transmit(port, packet.heartbeat(state.seq)) {
            True -> {
              let new_seq = { state.seq + 1 } % 256
              actor.continue(State(..state, seq: new_seq))
            }
            False -> actor.continue(state)
          }
        }
        None -> actor.continue(state)
      }
    }

    // Shutdown
    Shutdown -> {
      close(state.port)
      actor.stop()
    }
  }
}

fn reconnect(state: State) -> Result(State, String) {
  case open_serial_port(state.device, state.baud) {
    Ok(port) -> {
      log.info("Reconnected", [#("device", state.device)])
      let new_stats =
        Stats(..state.stats, reconnects: state.stats.reconnects + 1)
      Ok(State(..state, port: Some(port), stats: new_stats))
    }
    Error(e) -> Error(e)
  }
}

// ============================================================================
// Erlang FFI
// ============================================================================

fn transmit(port: Port, pkt: Packet) -> Bool {
  port_command(port, cobs.encode(packet.encode(pkt)))
}

fn close(port: Option(Port)) -> Nil {
  case port {
    Some(port) -> {
      let _ = close_port(port)
      Nil
    }
    None -> Nil
  }
}

@external(erlang, "viva_hardware_ffi", "open_serial_port")
fn open_serial_port(device: String, baud: Int) -> Result(Port, String)

@external(erlang, "viva_hardware_ffi", "port_event")
fn port_event(parent: process.Pid, message: Dynamic) -> Event

@external(erlang, "viva_hardware_ffi", "port_command")
fn port_command(port: Port, data: BitArray) -> Bool

@external(erlang, "viva_hardware_ffi", "close_port")
fn close_port(port: Port) -> Bool
