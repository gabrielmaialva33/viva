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
#![no_std]

#[cfg(not(target_arch = "wasm32"))]
extern crate std;

mod body;
pub mod inheritance;
mod memory;
mod protocol;
mod random;
mod soul;
#[cfg(not(target_arch = "wasm32"))]
pub mod trace;
mod wasm;
mod ziggurat;

const DT: f64 = 0.1;

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    core::arch::wasm32::unreachable()
}

#[cfg(target_arch = "wasm32")]
mod math {
    #[link(wasm_import_module = "Math")]
    unsafe extern "C" {
        #[link_name = "exp"]
        fn js_exp(x: f64) -> f64;
        #[link_name = "log"]
        fn js_log(x: f64) -> f64;
        #[link_name = "pow"]
        fn js_pow(x: f64, power: f64) -> f64;
    }

    pub fn exp(x: f64) -> f64 {
        unsafe { js_exp(x) }
    }

    pub fn log(x: f64) -> f64 {
        unsafe { js_log(x) }
    }

    // gleam/float.square_root is power(x, 0.5) on the JS target.
    pub fn sqrt_dt() -> f64 {
        unsafe { js_pow(super::DT, 0.5) }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod math {
    pub fn exp(x: f64) -> f64 {
        x.exp()
    }

    pub fn log(x: f64) -> f64 {
        x.ln()
    }

    pub fn sqrt_dt() -> f64 {
        super::DT.sqrt()
    }
}
