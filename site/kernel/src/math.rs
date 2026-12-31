//! `exp` and `log` with the same bits everywhere: correctly rounded, so the
//! answer is a property of the numbers and not of this code. For any double
//! it is the double nearest to the exact result. A browser's `Math.exp` and
//! `Math.log` only promise an approximation, and each engine has its own.
//!
//! Only `+ - * /`, comparisons and integers are used. IEEE 754 fixes the bits
//! of those, Rust never fuses them into an FMA, and WebAssembly has no other
//! rounding mode. No import, no libm, no relaxed SIMD. A native build needs
//! real doubles too, which the x87 of a 32-bit PC without SSE2 does not have.
//!
//! The fast path keeps a sum `hi + lo` with a proven bound on its error. When
//! both ends of that interval round to the same double, that is the answer.
//! Otherwise (about one `exp` in 17 thousand) 256-bit integers decide. The
//! hardest cases need some 120 significant bits, and `log` near 1 almost 160
//! after the point.
//!
//! `exact.rs` has the integers, and derives every table from them while
//! compiling. `test/reference.py` compares all of this with MPFR.

#[cfg(all(target_arch = "x86", not(target_feature = "sse2")))]
compile_error!("the x87 does not round to doubles");

use crate::exact::{self, FIRST, LN2, LOGS, POWERS, STEP, power};

/// Rust leaves the bits of `f64::NAN` open.
const NAN: f64 = f64::from_bits(0x7ff8_0000_0000_0000);
/// Below this, `exp` is 1 to the nearest double.
const TINY: f64 = power(-54);
/// Adding and subtracting these rounds to an integer and to a multiple of
/// 2^-34, because the sum has no room for the rest.
const SHIFT: f64 = 1.5 * power(52);
const SPLIT: f64 = 1.5 * power(18);

/// `f64::sqrt(DT)`, which `core` does not have. On both targets of Gleam it
/// is `pow(DT, 0.5)`.
pub fn sqrt_dt() -> f64 {
    0.31622776601683794
}

pub fn exp(x: f64) -> f64 {
    if x.is_nan() {
        return NAN;
    }
    if x.abs() < TINY {
        return 1.0;
    }
    if x.abs() > 708.0 {
        return if x > 709.782712893384 {
            f64::INFINITY
        } else if x < -745.1332191019412 {
            0.0
        } else {
            exact::exp(x) // near an overflow or a subnormal
        };
    }
    // x = k ln2/128 + r, |r| < 0.00271. `high` is exact, `r + rr` nearly so.
    let shifted = x * (128.0 * core::f64::consts::LOG2_E) + SHIFT;
    let k = shifted - SHIFT;
    let high = x - k * STEP.0;
    let low = k * STEP.1;
    let r = high - low;
    let rr = (high - r) - low;
    let k = k as i32;
    // e^r - 1 - r
    let tail = 1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0)));
    let q = rr + r * r * (0.5 + r * tail);
    // 2^(k/128) (1 + r + q). `t * rh` fits in a double: 26 bits each.
    let (t, tl) = POWERS[(k & 127) as usize];
    let rh = (r + SPLIT) - SPLIT;
    let product = t * rh;
    let hi = t + product;
    let lo = ((t - hi) + product) + (tl + (tl * (r + q) + t * ((r - rh) + q)));
    // Fourteen roundings and remainders of 2^-71 at most, plus one for the sum
    // below. 2^-68 is not enough: -0x1.447d87f027b5ep+6 would go wrong.
    const ERROR: f64 = power(-67);
    let down = hi + (lo - ERROR);
    if down == hi + (lo + ERROR) {
        down * power(k >> 7)
    } else {
        exact::exp(x)
    }
}

pub fn log(x: f64) -> f64 {
    if !(x > 0.0 && x < f64::INFINITY) {
        return if x == 0.0 {
            f64::NEG_INFINITY
        } else if x == f64::INFINITY {
            x
        } else {
            NAN
        };
    }
    if x == 1.0 {
        return 0.0; // the only exact case, so nothing else can tie
    }
    // x = 2^k z, with z from 0.6875 to 1.375, so that near 1 k is zero.
    let (bits, scaled) = if x < f64::MIN_POSITIVE {
        ((x * power(54)).to_bits(), 54)
    } else {
        (x.to_bits(), 0)
    };
    const FROM: u64 = 0x3fe6_0000_0000_0000;
    let k = (bits.wrapping_sub(FROM) as i64 >> 52) as i32;
    let z = f64::from_bits(bits.wrapping_sub((k as i64 as u64) << 52));
    let k = (k - scaled) as f64;
    // r = z n/256 - 1, |r| < 0.0027. It is exact: a multiple of 2^-61 below
    // 2^-8. So are the two products, which split the digits of z.
    let n = (256.0 / z + 0.5) as usize;
    let inverse = n as f64 / 256.0;
    let zh = f64::from_bits(z.to_bits() & !0xffff_ffff);
    let r = (zh * inverse - 1.0) + (z - zh) * inverse;
    // log(1 + r) - r
    let tail = 1.0 / 5.0 + r * (-1.0 / 6.0 + r * (1.0 / 7.0 + r * (-1.0 / 8.0)));
    let q = r * r * (-0.5 + r * (1.0 / 3.0 + r * (-0.25 + r * tail)));
    // k ln2 - log(n/256): `base` is exact, all its parts are multiples of 2^-42.
    let (c, cl) = LOGS[n - FIRST];
    let base = k * LN2.0 + c;
    let hi = base + r;
    let lo = ((base - hi) + r) + (q + (k * LN2.1 + cl));
    // `q` carries less than 4 roundings of r^2/2^53, and the rest is far smaller.
    let error = r * r * power(-51) + if base == 0.0 { 0.0 } else { power(-69) };
    let down = hi + (lo - error);
    let up = hi + (lo + error);
    if down == up || exact::log_is_above_middle(x, down, up) {
        up
    } else {
        down
    }
}
