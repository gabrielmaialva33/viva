//// Infra hardware protocol tests
////
//// Regression tests pinning the VIVA-Link framing and checksum formats.

import gleam/bit_array
import gleeunit/should
import viva/infra/hardware/cobs
import viva/infra/hardware/crc8
import viva/infra/hardware/packet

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
