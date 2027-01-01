//! The ABI used by kernel.mjs. Jobs write doubles to one page of scratch.
//! A field owns one disjoint, eight-byte aligned span of linear memory:
//! `[Field][Dweller; count][View; count]`. Only the last part is public.

use core::mem::{align_of, size_of};
use core::slice;

use crate::protocol::{self, Arms, Dweller, GROUP, Metrics, Rules, Trace, View};
use crate::soul::Modules;

/// `ENGINE`. An older kernel does not have this export, and imports `Math`.
#[cfg(feature = "portable-math")]
#[unsafe(no_mangle)]
extern "C" fn engine_version() -> u32 {
    crate::ENGINE
}

/// For the tests, which also lend them to the Gleam build.
#[cfg(feature = "portable-math")]
#[unsafe(no_mangle)]
extern "C" fn math_exp(x: f64) -> f64 {
    crate::math::exp(x)
}

#[cfg(feature = "portable-math")]
#[unsafe(no_mangle)]
extern "C" fn math_log(x: f64) -> f64 {
    crate::math::log(x)
}

#[unsafe(no_mangle)]
extern "C" fn healing_run(world: u32, condition: u32, seed: f64, out: &mut Metrics) {
    *out = protocol::healing_run(world, condition, good(seed));
}

#[unsafe(no_mangle)]
extern "C" fn modules_run(condition: u32, seed: f64, out: &mut Metrics) {
    *out = protocol::modules_run(condition, good(seed));
}

#[unsafe(no_mangle)]
extern "C" fn lives_run(seed: f64, out: &mut Arms) {
    *out = protocol::lives_run(good(seed));
}

#[unsafe(no_mangle)]
extern "C" fn twin(seed: f64, healing: bool, hurt: bool, out: &mut Trace) {
    *out = protocol::trauma_trace(good(seed), protocol::healing_modules(healing as u32), hurt);
}

/// `kernel.mjs` refuses a wrong seed with a good message. This is the same rule
/// for any other caller, who gets a trap.
fn good(seed: f64) -> f64 {
    let last = crate::LAST_SEED as f64;
    assert!(seed as i64 as f64 == seed && (-last..=last).contains(&seed));
    seed
}

struct Field {
    rules: Rules,
    count: usize,
}

const _: () = assert!(align_of::<Field>() == 8 && align_of::<Dweller>() == 8);

#[unsafe(no_mangle)]
extern "C" fn field_bytes(count: usize) -> usize {
    (size_of::<Field>() + count * (size_of::<Dweller>() + size_of::<View>())).next_multiple_of(8)
}

/// The caller supplies a fresh span of `field_bytes(count)` bytes.
#[unsafe(no_mangle)]
unsafe extern "C" fn field_init(
    field: *mut Field,
    count: usize,
    seed: f64,
    bits: u32,
    harm_chance: f64,
    swapped: bool,
    legacy: i32,
) -> *mut View {
    let modules = Modules::new(bits);
    let rules = Rules {
        modules,
        harm_chance,
        swapped,
        rebirth: (legacy >= 0).then_some(legacy as usize),
    };
    unsafe {
        field.write(Field { rules, count });
        let dwellers = field.add(1).cast::<Dweller>();
        for i in 0..count {
            let group_seed = good(seed + (i / GROUP) as f64);
            let id = (i % GROUP + 1) as u8;
            dwellers.add(i).write(Dweller::new(group_seed, id, modules));
        }
        update(field, |_, _| {})
    }
}

/// `field` must still own its initialized span. No Rust pointers survive
/// the call; the host can grow memory or recycle a freed span between calls.
unsafe fn update(field: *mut Field, run: impl FnOnce(&mut [Dweller], &mut Rules)) -> *mut View {
    unsafe {
        let count = (*field).count;
        let start = field.add(1).cast::<Dweller>();
        let dwellers = slice::from_raw_parts_mut(start, count);
        run(dwellers, &mut (*field).rules);
        let view = start.add(count).cast::<View>();
        for (i, d) in dwellers.iter().enumerate() {
            view.add(i).write(d.view());
        }
        view
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn field_advance(field: *mut Field, seconds: u32) {
    unsafe {
        update(field, |d, r| protocol::advance(d, r, seconds));
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn field_next_life(field: *mut Field, swapped: bool, legacy: usize) {
    unsafe {
        update(field, |d, r| protocol::next_life(d, r, swapped, legacy));
    }
}
