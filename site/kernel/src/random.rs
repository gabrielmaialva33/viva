//! `viva_math/random` via viva_math_exsss.mjs (OTP rand.erl, Apache-2.0,
//! Copyright Ericsson AB). Each pair of JS limbs fits in one 58-bit word.

use crate::math::{exp, log};
use crate::ziggurat::{FI, KI, WI};

const MASK: u64 = (1 << 58) - 1;
const R: f64 = 3.654152885361009;

#[derive(Clone, Copy)]
pub struct Seed {
    pub a: u64,
    pub b: u64,
}

impl Seed {
    /// `from_int` / `seed`: splitmix64, skipping zero words.
    pub fn new(seed: f64) -> Self {
        let mut x = seed as i64 as u64;
        let mut word = || loop {
            x = x.wrapping_add(0x9e3779b97f4a7c15);
            let z = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            let z = (z ^ (z >> 31)) & MASK;
            if z != 0 {
                break z;
            }
        };
        Self {
            a: word(),
            b: word(),
        }
    }

    /// `step` and `scramble`: emit from b *before* the transition.
    #[inline]
    fn word(&mut self) -> u64 {
        let a = self.a ^ ((self.a << 24) & MASK);
        let b = self.b;
        self.a = b;
        self.b = a ^ b ^ (a >> 11) ^ (b >> 41);
        let star = (b * 5) & MASK;
        let rotated = ((star << 7) | (star >> 51)) & MASK;
        (rotated * 9) & MASK
    }

    /// `uniformReal` / `refill`: keep 53 significant bits. A short word
    /// consumes a second draw, including for the unused `where` and `kind`.
    #[inline]
    pub fn uniform(&mut self) -> f64 {
        let mut bits = self.word() >> 2;
        let mut exponent = -56;
        loop {
            let size = 64 - bits.leading_zeros() as i32;
            if size >= 53 {
                let waste = size - 53;
                return scale(bits >> waste, exponent + waste);
            }
            let more = self.word();
            if bits != 0 {
                let missing = 53 - size;
                let full = (bits << missing) | (more >> (58 - missing));
                return scale(full, exponent - missing);
            }
            bits = more >> 2;
            if exponent < -900 && bits < 1 << 52 {
                bits = self.word() >> 2;
                exponent = -56;
            } else {
                exponent -= 56;
            }
        }
    }

    /// `rand:uniform_s(N, State)`, but from zero: discard the last, partial
    /// block of N so that every value is equally likely.
    pub fn below(&mut self, n: u64) -> u64 {
        loop {
            let word = self.word();
            let value = word % n;
            if word < n || word - value <= (1 << 58) - n {
                return value;
            }
        }
    }

    fn uniform53(&mut self) -> f64 {
        scale(self.word() >> 5, -53)
    }

    /// `standard_normal` / `normal`: ziggurat, including edge rejections.
    #[inline]
    pub fn normal(&mut self) -> f64 {
        loop {
            let word = self.word();
            let r = word >> 7;
            let i = r as u8 as usize;
            let x = (r as i64 as f64) * WI[i];
            let x = f64::from_bits(x.to_bits() | ((word & 64) << 57));
            if r < KI[i] {
                return x;
            }
            if i == 0 {
                return self.tail(word & 64 == 0);
            }
            if (FI[i - 1] - FI[i]) * self.uniform53() + FI[i] < exp(-0.5 * x * x) {
                return x;
            }
        }
    }

    #[cold]
    fn tail(&mut self, positive: bool) -> f64 {
        loop {
            let x = (-1.0 / R) * log(self.uniform53());
            let y = -log(self.uniform53());
            if y + y > x * x {
                return if positive { R + x } else { -R - x };
            }
        }
    }
}

// All powers of two reached by refill are normal, including the end game.
fn scale(bits: u64, exponent: i32) -> f64 {
    (bits as i64 as f64) * f64::from_bits(((exponent + 1023) as u64) << 52)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exsss_javascript_streams() {
        let mut world = Seed::new(42.0);
        let mut noise = world;
        for i in 1..=10_000 {
            let u = world.uniform();
            let z = noise.normal();
            match i {
                3 => assert_eq!(u, 0.008882807305278571), // refill
                5397 => assert_eq!(z, -4.09626579497204), // tail
                10_000 => {
                    assert_eq!(u, 0.25943196958562126);
                    assert_eq!(z, 0.15213377863737387);
                }
                _ => {}
            }
        }
    }
}
