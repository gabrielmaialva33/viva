//// Infra hardware protocol tests
////
//// Regression tests pinning the VIVA-Link framing and checksum formats.

import gleam/bit_array
import gleam/erlang/process
import gleam/option.{type Option, None, Some}
import gleeunit/should
import viva/infra/hardware/body
import viva/infra/hardware/cobs
import viva/infra/hardware/crc8
import viva/infra/hardware/packet
import viva/infra/hardware/port_manager

// =============================================================================
// CRC-8 (polynomial 0x07, init 0x00 - same as SMBus)
// =============================================================================

pub fn crc8_check_value_test() {
  // Standard check value for CRC-8/SMBus over ASCII "123456789"
  crc8.compute(<<"123456789">>) |> should.equal(0xF4)
}

pub fn crc8_verify_roundtrip_test() {
  let data = <<1, 2, 3, 4, 5>>
  let framed = crc8.append(data)
  crc8.verify(framed) |> should.be_true
}

pub fn crc8_verify_detects_corruption_test() {
  let data = <<1, 2, 3, 4, 5>>
  let framed = crc8.append(data)
  let corrupted = <<1, 9, 3, 4, 5, 0>>
  crc8.verify(corrupted) |> should.be_false
}

// =============================================================================
// COBS framing
// =============================================================================

pub fn cobs_roundtrip_empty_test() {
  roundtrip(<<>>)
}

pub fn cobs_roundtrip_single_zero_test() {
  roundtrip(<<0>>)
}

pub fn cobs_roundtrip_plain_test() {
  roundtrip(<<1, 2, 3>>)
}

pub fn cobs_roundtrip_consecutive_zeros_test() {
  roundtrip(<<0, 0, 1, 0>>)
}

pub fn cobs_roundtrip_long_block_over_254_test() {
  // 300 non-zero bytes force the 0xFF chunk path
  let long = bytes_from_list(list_of_sevens(300))
  roundtrip(long)
}

pub fn cobs_encoded_has_no_zero_bytes_test() {
  // 200 bytes including zeros: encoded output must contain no 0x00
  // other than the trailing delimiter
  let data =
    bytes_from_list(
      list.append(list_of_sevens(100), [0])
      |> list.append(list_of_sevens(99)),
    )
  let encoded = cobs.encode(data)
  let size = bit_array.byte_size(encoded)
  let without_delimiter = case bit_array.slice(encoded, 0, size - 1) {
    Ok(rest) -> rest
    Error(_) -> <<>>
  }
  contains_zero(without_delimiter) |> should.be_false
}

pub fn cobs_decode_rejects_zero_in_stream_test() {
  case cobs.decode(<<1, 0, 2>>) {
    Ok(_) -> should.fail()
    Error(_) -> Nil
  }
}

// =============================================================================
// Packets
// =============================================================================

pub fn packet_pad_state_roundtrip_test() {
  let pkt =
    packet.PacketPadState(packet.PadState(
      seq: 42,
      pleasure: 0.5,
      arousal: -0.3,
      dominance: 0.25,
    ))
  let bytes = packet.encode(pkt)
  case packet.decode(bytes) {
    Ok(packet.PacketPadState(s)) -> {
      s.seq |> should.equal(42)
      // float32 wire format: compare with tolerance
      s.pleasure |> should.equal(0.5)
      s.dominance |> should.equal(0.25)
      should.be_true(s.arousal <. -0.299 && s.arousal >. -0.301)
    }
    Ok(_) -> should.fail()
    Error(_) -> should.fail()
  }
}

pub fn packet_corrupted_crc_rejected_test() {
  let pkt = packet.PacketHeartbeat(packet.Heartbeat(seq: 7))
  let bytes = packet.encode(pkt)
  let size = bit_array.byte_size(bytes)
  let corrupted = case bit_array.slice(bytes, 0, size - 1) {
    Ok(rest) -> bit_array.append(rest, <<0>>)
    Error(_) -> <<>>
  }
  case packet.decode(corrupted) {
    Ok(_) -> should.fail()
    Error(e) -> e |> should.equal("CRC mismatch")
  }
}

// =============================================================================
// Helpers
// =============================================================================

fn roundtrip(data: BitArray) {
  let encoded = cobs.encode(data)
  let size = bit_array.byte_size(encoded)
  let stripped = case bit_array.slice(encoded, 0, size - 1) {
    Ok(rest) -> rest
    Error(_) -> <<>>
  }
  case cobs.decode(stripped) {
    Ok(decoded) -> decoded |> should.equal(data)
    Error(_e) -> should.fail()
  }
}

fn contains_zero(data: BitArray) -> Bool {
  case data {
    <<>> -> False
    <<0, _:bits>> -> True
    <<_, rest:bits>> -> contains_zero(rest)
    _ -> False
  }
}

fn list_of_sevens(n: Int) -> List(Int) {
  case n <= 0 {
    True -> []
    False -> [7, ..list_of_sevens(n - 1)]
  }
}

@external(erlang, "erlang", "list_to_binary")
fn bytes_from_list(data: List(Int)) -> BitArray

import gleam/list

pub fn missing_serial_device_leaves_manager_usable_test() {
  assert_unavailable("")
  assert_unavailable("/dev/null")
}

fn assert_unavailable(device: String) {
  let assert Ok(manager) = port_manager.start(device, 115_200)
  port_manager.send(manager, packet.heartbeat(0))
  process.send(manager, port_manager.HeartbeatTick)
  process.send(manager, port_manager.PortClosed)
  port_manager.send(manager, packet.heartbeat(1))
  port_manager.get_stats(manager)
  |> should.equal(port_manager.Stats(0, 0, 0, 0))
  shutdown_manager(manager)
}

pub fn serial_port_transmits_receives_and_reconnects_test() {
  with_serial_peer(fn(peer, device) {
    let assert Ok(manager) = port_manager.start(device, 115_200)
    let received = process.new_subject()
    port_manager.subscribe(manager, received)
    port_manager.get_stats(manager)
    |> should.equal(port_manager.Stats(0, 0, 0, 0))

    let sent = packet.heartbeat(42)
    let framed = cobs.encode(packet.encode(sent))
    port_manager.send(manager, sent)
    exchange(peer, <<1, framed:bits>>) |> should.equal(framed)
    port_manager.get_stats(manager).packets_sent |> should.equal(1)

    let heartbeat = cobs.encode(packet.encode(packet.heartbeat(0)))
    process.send(manager, port_manager.HeartbeatTick)
    exchange(peer, <<1, heartbeat:bits>>) |> should.equal(heartbeat)

    let assert <<first, rest:bits>> = framed
    exchange(peer, <<2, first>>) |> should.equal(<<>>)
    exchange(peer, <<2, rest:bits>>) |> should.equal(<<>>)
    process.receive(received, 1000) |> should.equal(Ok(sent))

    exchange(peer, <<2, first>>) |> should.equal(<<>>)
    exchange(peer, <<3>>) |> should.equal(<<>>)
    await_reconnect(manager, 100)

    exchange(peer, <<2, framed:bits>>) |> should.equal(<<>>)
    process.receive(received, 1000) |> should.equal(Ok(sent))
    port_manager.send(manager, sent)
    exchange(peer, <<1, framed:bits>>) |> should.equal(framed)
    port_manager.get_stats(manager)
    |> should.equal(port_manager.Stats(2, 2, 0, 1))
    shutdown_manager(manager)
  })
}

pub fn body_schedules_one_poll_after_each_read_test() {
  with_serial_peer(fn(peer, device) {
    let assert Ok(controller) = body.start(serial_target(device))
    let assert Ok(pid) = process.subject_owner(controller)
    let sensations = process.new_subject()
    body.subscribe(controller, sensations)

    with_poll_trace(pid, fn() {
      next_poll_event() |> should.equal(Scheduled(100))
      next_poll_event() |> should.equal(ReadStarted(100))

      let valid = "S,123,456,1"
      let sensation = body.Sensation(light: 123, noise: 456, touch: True)
      exchange(peer, <<2, valid:utf8, 10>>) |> should.equal(<<>>)
      assert_single_follow_up(Some(valid))
      process.receive(sensations, 1000) |> should.equal(Ok(sensation))

      let invalid = "S,invalid,456,1"
      exchange(peer, <<2, invalid:utf8, 10>>) |> should.equal(<<>>)
      assert_single_follow_up(Some(invalid))

      exchange(peer, <<3>>) |> should.equal(<<>>)
      assert_single_follow_up(None)
      body.get_sensation(controller) |> should.equal(Some(sensation))
      process.receive(sensations, 0) |> should.equal(Error(Nil))
    })
    process.send(controller, body.Shutdown)
  })
}

fn assert_single_follow_up(line: Option(String)) {
  next_poll_event() |> should.equal(ReadFinished(line))
  next_poll_event() |> should.equal(Scheduled(50))
  next_poll_event() |> should.equal(ReadStarted(100))
}

type PollEvent {
  Scheduled(Int)
  ReadStarted(Int)
  ReadFinished(Option(String))
}

@external(erlang, "hardware_test_ffi", "serial_target")
fn serial_target(device: String) -> String

@external(erlang, "hardware_test_ffi", "with_poll_trace")
fn with_poll_trace(pid: process.Pid, run: fn() -> Nil) -> Nil

@external(erlang, "hardware_test_ffi", "next_poll_event")
fn next_poll_event() -> PollEvent

fn await_reconnect(
  manager: process.Subject(port_manager.Message),
  attempts: Int,
) -> Nil {
  case port_manager.get_stats(manager).reconnects, attempts {
    1, _ -> Nil
    _, 0 -> should.fail()
    _, _ -> {
      process.sleep(10)
      await_reconnect(manager, attempts - 1)
    }
  }
}

fn shutdown_manager(manager: process.Subject(port_manager.Message)) -> Nil {
  let assert Ok(pid) = process.subject_owner(manager)
  let monitor = process.monitor(pid)
  port_manager.shutdown(manager)
  let assert Ok(process.ProcessDown(_, _, process.Normal)) =
    process.new_selector()
    |> process.select_specific_monitor(monitor, fn(down) { down })
    |> process.selector_receive(1000)
  Nil
}

type SerialPeer

@external(erlang, "hardware_test_ffi", "with_serial_peer")
fn with_serial_peer(run: fn(SerialPeer, String) -> Nil) -> Nil

@external(erlang, "hardware_test_ffi", "exchange")
fn exchange(peer: SerialPeer, command: BitArray) -> BitArray
