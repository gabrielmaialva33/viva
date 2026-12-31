import gleam/erlang/process
import gleam/list
import gleam/option.{Some}
import viva/soul/pad_glyph
import viva/soul/resonance
import viva/soul/soul
import viva/soul/soul_pool
import viva/types
import viva/utils/range.{range_inclusive}
import viva_emotion/pad
import viva_glyph/glyph

/// No accumulated drift when neutral souls resonate.
pub fn neutral_event_is_inert_test() {
  let state = soul.init(1, types.default_config("test"))
  let event = resonance.ResonanceEvent(1, 2, state.current_glyph, 1.0, 0)
  assert resonance.apply_resonance(pad.neutral(), event, 1.0) == pad.neutral()
}

/// Every possible coordinate decodes into its own quantization bin.
pub fn round_trip_coordinates_test() {
  list.each(range_inclusive(0, 255), fn(i) {
    let p = pad_glyph.decode(glyph.new([i, i, i, 0]))
    let assert [x, y, z, _] = pad_glyph.encode(p).tokens
    assert x == i && y == i && z == i
  })
}

/// The momentum pool and full soul should speak the same glyph format.
pub fn pool_glyph_matches_soul_test() {
  let initial = soul.init(1, types.default_config("test"))
  let assert Ok(pool) = soul_pool.start()
  let id = soul_pool.spawn(pool)
  let assert Some(before) = soul_pool.get_state(pool, id)
  assert before.glyph == initial.current_glyph
  soul_pool.apply_delta(pool, id, -1.0, 0.0, 1.0)
  soul_pool.tick_all(pool, 1.0)
  let assert Some(after) = soul_pool.get_state(pool, id)
  let assert Ok(pid) = process.subject_owner(pool)
  process.unlink(pid)
  process.kill(pid)
  let moved = soul.advance(initial, soul.Delta(-1.0, 0.0, 1.0))
  assert after.glyph == moved.current_glyph
  assert pad_glyph.decode(after.glyph) == after.pad
}
