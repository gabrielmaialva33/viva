//! 256-bit fixed point for `math`: the tables, and the rare results too close
//! to the middle of two doubles for the fast path.

/// The low four words are the fraction. Negative numbers are two's complement.
type Big = [u64; 5];

const ZERO: Big = [0; 5];
const ONE: Big = [0, 0, 0, 0, 1];

/// 2^n as a double, for normal doubles.
pub const fn power(n: i32) -> f64 {
    f64::from_bits(((n + 1023) as u64) << 52)
}

const fn add(a: Big, b: Big) -> Big {
    let mut sum = ZERO;
    let (mut carry, mut i) = (0, 0);
    while i < 5 {
        let word = a[i] as u128 + b[i] as u128 + carry;
        sum[i] = word as u64;
        carry = word >> 64;
        i += 1;
    }
    sum
}

const fn negate(a: Big) -> Big {
    let one = [1, 0, 0, 0, 0];
    add([!a[0], !a[1], !a[2], !a[3], !a[4]], one)
}

const fn signed(a: Big, negative: bool) -> Big {
    if negative { negate(a) } else { a }
}

/// Both positive. Cut below 2^-256.
const fn multiply(a: Big, b: Big) -> Big {
    let mut words = [0; 10];
    let mut i = 0;
    while i < 5 {
        let (mut carry, mut j) = (0, 0);
        while j < 5 {
            let word = a[i] as u128 * b[j] as u128 + words[i + j] as u128 + carry;
            words[i + j] = word as u64;
            carry = word >> 64;
            j += 1;
        }
        words[i + 5] = carry as u64;
        i += 1;
    }
    [words[4], words[5], words[6], words[7], words[8]]
}

const fn times(a: Big, n: u64) -> Big {
    let mut product = ZERO;
    let (mut carry, mut i) = (0, 0);
    while i < 5 {
        let word = a[i] as u128 * n as u128 + carry;
        product[i] = word as u64;
        carry = word >> 64;
        i += 1;
    }
    product
}

const fn divide(a: Big, n: u64) -> Big {
    let mut quotient = ZERO;
    let (mut rest, mut i) = (0, 5);
    while i > 0 {
        i -= 1;
        let word = (rest << 64) | a[i] as u128;
        quotient[i] = (word / n as u128) as u64;
        rest = word % n as u128;
    }
    quotient
}

/// m 2^exponent, which has no bits below 2^-256.
const fn place(m: u64, exponent: i32) -> Big {
    let at = 256 + exponent;
    assert!(at >= 0);
    let mut big = ZERO;
    let (word, shift) = (at as usize / 64, at as usize % 64);
    let wide = (m as u128) << shift;
    big[word] = wide as u64;
    if word < 4 {
        big[word + 1] = (wide >> 64) as u64;
    }
    big
}

/// The integer and the exponent of a normal double.
const fn parts(x: f64) -> (u64, i32) {
    let bits = x.to_bits();
    let exponent = (bits >> 52) as i32 & 0x7ff;
    (bits & ((1 << 52) - 1) | 1 << 52, exponent - 1075)
}

/// `x` 2^scale.
const fn from(x: f64, scale: i32) -> Big {
    if x == 0.0 {
        return ZERO;
    }
    let (m, exponent) = parts(x);
    signed(place(m, exponent + scale), x < 0.0)
}

/// The double nearest to a 2^scale, also when it is subnormal. `a` is positive.
const fn round(a: Big, scale: i32) -> f64 {
    let mut word = 4;
    while word > 0 && a[word] == 0 {
        word -= 1;
    }
    if a[word] == 0 {
        return 0.0;
    }
    let top = word as i32 * 64 + 63 - a[word].leading_zeros() as i32;
    let exponent = top - 256 + scale;
    // Of the last bit kept: 53 of them, or down to 2^-1074.
    let last = if exponent < -1022 {
        256 - 1074 - scale
    } else {
        top - 52
    };
    if last <= 0 {
        // Few bits: exact.
        return (a[0] as f64) * power(scale - 256);
    }
    // One more bit, to round half up. Only an exact middle would need more.
    let (word, shift) = ((last - 1) as usize / 64, (last - 1) as usize % 64);
    let above = if word < 4 { a[word + 1] } else { 0 };
    let kept = ((above as u128) << 64 | a[word] as u128) >> shift;
    let m = ((kept as u64 & ((1 << 54) - 1)) + 1) >> 1;
    // The leading bit of `m` adds one to the exponent, and so does a carry.
    let below = if exponent < -1022 { 0 } else { exponent + 1022 };
    f64::from_bits(((below as u64) << 52) + m)
}

const fn above(a: Big, b: Big) -> bool {
    let mut i = 4;
    while i > 0 && a[i] == b[i] {
        i -= 1;
    }
    a[i] > b[i]
}

const TERMS: usize = 21;

/// 1/n!
const INVERSE_FACTORIALS: [Big; TERMS] = {
    let mut all = [ONE; TERMS];
    let mut n = 1;
    while n < TERMS {
        all[n] = divide(all[n - 1], n as u64);
        n += 1;
    }
    all
};

/// e^t for t from 0 to 0.7: the series of e^(t/1024), then ten squares. The
/// error is below 2^-240.
const fn exp_small(t: Big) -> Big {
    let t = divide(t, 1024);
    let mut sum = INVERSE_FACTORIALS[TERMS - 1];
    let mut n = TERMS - 1;
    while n > 0 {
        n -= 1;
        sum = add(multiply(sum, t), INVERSE_FACTORIALS[n]);
    }
    let mut i = 0;
    while i < 10 {
        sum = multiply(sum, sum);
        i += 1;
    }
    sum
}

/// (f, k) with e^x = f 2^k and f from 1 to a little over 2. `near` is `x` as
/// a double.
fn exp_parts(x: Big, near: f64) -> (Big, i32) {
    // Rounding down, a little early: x - k ln2 is never negative.
    let k = (near * core::f64::consts::LOG2_E - power(-20) + 2048.0) as i32 - 2048;
    let whole = times(LN2_BIG, k.unsigned_abs() as u64);
    (exp_small(add(x, signed(whole, k > 0))), k)
}

#[cold]
pub fn exp(x: f64) -> f64 {
    let (f, k) = exp_parts(from(x, 0), x);
    round(f, k)
}

/// Whether log(x) is above the middle of two neighbours, that is, whether x
/// is above e^middle.
#[cold]
pub fn log_is_above_middle(x: f64, down: f64, up: f64) -> bool {
    let (f, k) = exp_parts(add(from(down, -1), from(up, -1)), down);
    let (x, scale) = if x < f64::MIN_POSITIVE {
        (x * power(54), -54)
    } else {
        (x, 0)
    };
    above(from(x, scale - k), f)
}

/// log((m + 1) / m) = 2 atanh(1 / (2m + 1))
const fn log_step(m: u64) -> Big {
    let q = 2 * m + 1;
    let mut term = divide(times(ONE, 2), q);
    let mut sum = ZERO;
    let mut n = 1;
    while above(term, ZERO) {
        sum = add(sum, divide(term, n));
        term = divide(term, q * q);
        n += 2;
    }
    sum
}

const LN2_BIG: Big = log_between(128, 256);

/// log(b / a)
const fn log_between(a: u64, b: u64) -> Big {
    let (mut sum, mut m) = (ZERO, a);
    while m < b {
        sum = add(sum, log_step(m));
        m += 1;
    }
    sum
}

/// `a` as a sum of two doubles: the first is a multiple of 2^-bits.
const fn split(a: Big, bits: i32) -> (f64, f64) {
    let grid = power(bits);
    let high = (round(a, 0) * grid + 0.5) as u64 as f64 / grid;
    let rest = add(a, negate(from(high, 0)));
    let low = if rest[4] >> 63 == 1 {
        -round(negate(rest), 0)
    } else {
        round(rest, 0)
    };
    (high, low)
}

pub const LN2: (f64, f64) = split(LN2_BIG, 42);
/// ln2 / 128
pub const STEP: (f64, f64) = split(divide(LN2_BIG, 128), 42);

/// 2^(i/128)
pub static POWERS: [(f64, f64); 128] = {
    let root = exp_small(divide(LN2_BIG, 128));
    let mut all = [(0.0, 0.0); 128];
    let (mut value, mut i) = (ONE, 0);
    while i < 128 {
        all[i] = split(value, 25);
        value = multiply(value, root);
        i += 1;
    }
    all
};

pub const FIRST: usize = 186;
const LAST: usize = 372;

/// -log(n/256), from `FIRST` to `LAST`
pub static LOGS: [(f64, f64); LAST - FIRST + 1] = {
    let mut all = [(0.0, 0.0); LAST - FIRST + 1];
    let mut sum = ZERO;
    let mut n = 256;
    while n > FIRST {
        n -= 1;
        sum = add(sum, log_step(n as u64));
        all[n - FIRST] = split(sum, 42);
    }
    sum = ZERO;
    n = 256;
    while n < LAST {
        sum = add(sum, log_step(n as u64));
        n += 1;
        let (high, low) = split(sum, 42);
        all[n - FIRST] = (-high, -low);
    }
    all
};
