//! The 10 Hz path from `viva_lab` through `viva/experiments/module_ablation`.
//! One instance per worker. `kernel.mjs` owns the buffers; no heap, shared
//! memory, clock or ambient randomness is required by the simulation.
//!
//! The protocol never reads cognition (narrative, imprint, inner life or
//! self-model), classification, trajectories, karma totals, clear light,
//! access counts or the resonance event log. None feeds PAD, body, safety,
//! recall, heir selection or the independent noise and world streams. The
//! inherited *current* glyph is only used for a trajectory before Step
//! replaces it. The bank's clock suffices for aging; `observe` tests despair
//! and suffering once a second, not the supervisor's lifespan or bardo.
//!
//! All stimuli here have intensity 0.8. Context glyphs are four copies of
//! one token, so their similarity is exactly 0 or 1. There are only four
//! visited contexts; the unused neutral place can never evict one of them.
//! The full four-token PAD glyph is still needed for resonance.
//! Module switches never change across lives, so a memory-off run needs
//! no bank updates. The body and place exposure still advance with their
//! influence disabled: the field displays both and suffering can kill.
//!
//! `inheritance` is `viva/experiments/inheritance`. It does go through the
//! bardo, so it also needs the clear light and the karma of this life. The
//! browser does not call it: `native/viva_inheritance` is a program that does.
//!
//! `math` gives every machine the same `exp` and `log`, and `ENGINE` numbers
//! the results. `native/viva_inheritance` compiles these files without the
//! feature `portable-math`: it has to repeat the BEAM, which uses the libm of
//! the system, so it does too.
#![no_std]
// The other package that compiles this file does not have the feature.
#![allow(unexpected_cfgs)]

#[cfg(not(target_arch = "wasm32"))]
extern crate std;

mod body;
#[cfg(all(test, feature = "portable-math"))]
mod engine_test;
#[cfg(feature = "portable-math")]
mod exact;
pub mod inheritance;
#[cfg(feature = "portable-math")]
mod math;
#[cfg(not(feature = "portable-math"))]
#[path = "libm.rs"]
mod math;
mod memory;
mod protocol;
mod random;
mod soul;
#[cfg(not(target_arch = "wasm32"))]
pub mod trace;
mod wasm;
mod ziggurat;

const DT: f64 = 0.1;

/// Farthest seed of a group from zero, as `last_of_group` in
/// `viva/utils/seeds`. The seed of a soul is `seed * 1000 + ...` plus 1_000_000
/// for each life, so it stays an exact double for as many lives as fit in
/// `Dweller::life`.
pub const LAST_SEED: i64 = 1 << 42;

/// Which numbers a seed gives. Raise it with any change that moves a bit of
/// a result, and never compare or resume a life across two values.
///
/// 1: `Math.exp` and `Math.log` of the browser, so one answer per browser.
/// 2: `math`, one answer everywhere.
#[cfg(feature = "portable-math")]
const ENGINE: u32 = 2;

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    core::arch::wasm32::unreachable()
}
