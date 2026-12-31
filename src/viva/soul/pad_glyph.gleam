//// Only for the soul's PAD glyphs, not arbitrary RVQ or context tokens.

import gleam/float
import gleam/int
import viva_emotion/pad.{type Pad}
import viva_glyph/glyph.{type Glyph}
import viva_math/common

/// The neutral PAD and its magnitude all lie in bin 127.
@internal
pub const neutral_tokens = [127, 127, 127, 127]

/// Preserve the soul's original four-byte format: P, A, D, mean magnitude.
@internal
pub fn encode(p: Pad) -> Glyph {
  let magnitude =
    float.absolute_value(p.pleasure)
    +. float.absolute_value(p.arousal)
    +. float.absolute_value(p.dominance)
  glyph.new([
    token(p.pleasure),
    token(p.arousal),
    token(p.dominance),
    token(magnitude /. 3.0),
  ])
}

fn token(value: Float) -> Int {
  let normalized = common.clamp({ value +. 1.0 } /. 2.0, 0.0, 1.0)
  float.truncate(normalized *. 255.0)
}

/// Reconstruct each truncated bin at its midpoint, preserving exact endpoints.
@internal
pub fn decode(g: Glyph) -> Pad {
  case g.tokens {
    [p, a, d, _] -> pad.new(component(p), component(a), component(d))
    _ -> pad.neutral()
  }
}

fn component(token: Int) -> Float {
  case token {
    0 -> -1.0
    255 -> 1.0
    _ -> int.to_float(token - 127) *. 2.0 /. 255.0
  }
}
