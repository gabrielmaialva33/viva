//// Safety - Learning that a place no longer hurts
////
//// Fear is not erased. Calm time lived in a place builds a separate belief
//// that it became safe, and that belief holds back the bad memory. One new
//// blow removes it at once, as in reinstatement of extinguished fear
//// (Bouton & King 1983; Quirk 2002).
////
//// Calm is measured in harms that should have happened by now, at the rate
//// this place used to hurt. A fixed number of seconds would trust a rarely
//// dangerous place far too soon.

import gleam/float
import gleam/int
import gleam/list
import viva_glyph/glyph.{type Glyph}

/// What a soul lived in each place, the current one first.
pub type Safety {
  Safety(places: List(Place))
}

/// Exposure to one context, in simulated seconds.
pub type Place {
  Place(
    context: Glyph,
    /// Time lived here in total
    exposure: Float,
    /// Blows taken here
    harms: Int,
    /// Exposure when the last blow landed
    exposure_at_harm: Float,
  )
}

/// Places remembered; beyond this the least recently visited is dropped, and
/// goes back to being feared as much as its memories say.
pub const capacity: Int = 128

/// Exposure assumed before the first visit, in seconds. It keeps a single
/// early blow from looking like a very frequent one.
const prior_exposure = 60.0

/// Odds against a dangerous place having become safe. Once the harm rate is
/// known, a place that still hurts is trusted 0.7% on average whatever the
/// rate: ln(1 + odds) / odds.
const odds_against = 1000.0

/// Far beyond any life; it only keeps the arithmetic finite.
const max_exposure = 1.0e12

/// Start in a context.
pub fn new(context: Glyph) -> Safety {
  Safety([unknown(context)])
}

fn unknown(context: Glyph) -> Place {
  Place(context: context, exposure: 0.0, harms: 0, exposure_at_harm: 0.0)
}

/// Go to a context, resuming what was learned there.
pub fn enter(safety: Safety, context: Glyph) -> Safety {
  let #(here, others) =
    list.partition(safety.places, fn(p) { glyph.equals(p.context, context) })
  let place = case here {
    [place, ..] -> place
    [] -> unknown(context)
  }
  Safety([place, ..list.take(others, capacity - 1)])
}

/// Live here for `dt` seconds without being hurt.
pub fn stay(safety: Safety, dt: Float) -> Safety {
  case safety.places {
    [place, ..others] ->
      Safety([
        Place(..place, exposure: float.min(place.exposure +. dt, max_exposure)),
        ..others
      ])
    [] -> safety
  }
}

/// Take a blow here: the calm starts over.
pub fn hurt(safety: Safety) -> Safety {
  case safety.places {
    [place, ..others] ->
      Safety([
        Place(..place, harms: place.harms + 1, exposure_at_harm: place.exposure),
        ..others
      ])
    [] -> safety
  }
}

/// Belief that the current place became safe (0-1): the posterior odds after
/// the harms that were expected and never came. A place never felt to hurt in
/// this life counts as one blow, so fear inherited from another life, or
/// brought from a similar place, can heal too.
pub fn trust(safety: Safety) -> Float {
  case safety.places {
    [place, ..] -> {
      let harms = int.to_float(int.max(place.harms, 1))
      let rate = harms /. { place.exposure_at_harm +. prior_exposure }
      let missed = rate *. { place.exposure -. place.exposure_at_harm }
      1.0 /. { 1.0 +. odds_against *. float.exponential(0.0 -. missed) }
    }
    [] -> 0.0
  }
}
