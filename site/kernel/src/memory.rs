//! `viva/memory/{memory,safety}`. Recollection is newest first. A different
//! fold (even summing numerators and dividing once) changes the experiment.

use crate::DT;
use crate::math::exp;
use crate::soul::Pad;

pub const CAPACITY: usize = 512;
const KARMA: f64 = 0.8 * 0.8;

/// `types.default_legacy`.
pub const LEGACY: usize = 32;

// `bardo.transcendence_threshold`. No memory of these protocols reaches it, so
// no death gives glyphs to the Creator, and it gives none to the newborn.
const _: () = assert!(KARMA <= 0.7);

#[derive(Clone, Copy, Default)]
pub struct Place {
    pub exposure: f64,
    pub exposure_at_harm: f64,
    pub harms: u32,
}

impl Place {
    pub fn hurt(&mut self) {
        self.harms += 1;
        self.exposure_at_harm = self.exposure;
    }

    pub fn stay(&mut self) {
        self.exposure = (self.exposure + DT).min(1.0e12);
    }

    pub fn trust(&self) -> f64 {
        let rate = self.harms.max(1) as f64 / (self.exposure_at_harm + 60.0);
        let missed = rate * (self.exposure - self.exposure_at_harm);
        1.0 / (1.0 + 1000.0 * exp(0.0 - missed))
    }
}

#[derive(Clone, Copy, Default)]
pub struct Trace {
    pub feeling: Pad,
    pub weight: f64,
}

impl Trace {
    fn join(self, b: Self) -> Self {
        let weight = self.weight + b.weight;
        if weight > 0.0 {
            Self {
                feeling: self.feeling.lerp(b.feeling, b.weight / weight),
                weight,
            }
        } else {
            self
        }
    }
}

fn evidence(weight: f64) -> f64 {
    weight / (weight + 1.0)
}

#[derive(Clone, Copy, Default)]
pub struct Recollection {
    pub feeling: Pad,
    pub confidence: f64,
    pub pain: Trace,
    pub other: Trace,
    before: f64,
}

impl Recollection {
    /// `soul.remember_into` and `memory.hold_back_pain`. Even with no pain,
    /// multiplying and dividing by the same evidence can round differently.
    pub fn remember_into(&self, target: Pad, here: &Place, healing: bool) -> Pad {
        if self.confidence == 0.0 {
            return target;
        }
        let feared = target.lerp(self.feeling, 0.3 * self.confidence);
        if healing {
            let (feeling, after) = if self.pain.weight == 0.0 {
                (self.other.feeling, self.before)
            } else {
                let held = Trace {
                    weight: self.pain.weight * (1.0 - here.trust()),
                    ..self.pain
                };
                let left = self.other.join(held);
                (left.feeling, evidence(left.weight))
            };
            let confidence = self.confidence * after / self.before;
            let healed = target.lerp(feeling, 0.3 * confidence);
            if healed.p > feared.p {
                return healed;
            }
        }
        feared
    }

    pub fn fade(&mut self, factor: f64) {
        self.confidence *= factor;
        if self.confidence <= 0.001 {
            self.confidence = 0.0;
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct Memory {
    pub tokens: [u8; 3],
    pub context: u8,
    pub painful: bool,
}

/// `types.Past`: what a life leaves, taken once and handed over many times.
/// Newest first like the bank in Gleam: `shuffle` depends on the order.
#[derive(Clone, Copy)]
pub struct Past {
    pub memories: [Memory; LEGACY],
    pub felt_at: [f64; LEGACY],
    pub len: usize,
    pub places: [Place; 4],
}

impl Past {
    /// `types.no_past`.
    pub const NONE: Self = Self {
        memories: [Memory {
            tokens: [0; 3],
            context: 0,
            painful: false,
        }; LEGACY],
        felt_at: [0.0; LEGACY],
        len: 0,
        places: [Place {
            exposure: 0.0,
            exposure_at_harm: 0.0,
            harms: 0,
        }; 4],
    };
}

#[derive(Clone, Copy)]
pub struct Bank {
    // Keep times separate to avoid padding each five-byte memory to 16 bytes.
    memories: [Memory; CAPACITY],
    felt_at: [f64; CAPACITY],
    next: usize,
    len: usize,
    pub clock: f64,
}

impl Bank {
    pub fn new() -> Self {
        Self {
            memories: [Memory::default(); CAPACITY],
            felt_at: [0.0; CAPACITY],
            next: 0,
            len: 0,
            clock: 0.0,
        }
    }

    /// `remember` / `forget_weakest`: with equal karma the oldest is
    /// always weakest, and loses ties, so the bank is a ring.
    pub fn remember(&mut self, feeling: Pad, context: u8, painful: bool) {
        self.memories[self.next] = Memory {
            tokens: feeling.tokens(),
            context,
            painful,
        };
        self.felt_at[self.next] = self.clock;
        self.next = (self.next + 1) % CAPACITY;
        self.len = (self.len + 1).min(CAPACITY);
    }

    fn newest_first(&self) -> impl Iterator<Item = usize> + use<> {
        let next = self.next;
        (1..=self.len).map(move |i| (next + CAPACITY - i) % CAPACITY)
    }

    /// `legacy` and `from_transcendent`: preserve ages relative to birth.
    pub fn inherit(&mut self, count: usize) {
        self.len = self.len.min(count);
        for i in self.newest_first() {
            self.felt_at[i] -= self.clock;
        }
        self.clock = 0.0;
    }

    /// `legacy`: with equal karma the newest memories are the strongest.
    pub fn leave(&self, places: [Place; 4]) -> Past {
        let mut past = Past {
            places,
            ..Past::NONE
        };
        for i in self.newest_first().take(LEGACY) {
            past.memories[past.len] = self.memories[i];
            past.felt_at[past.len] = self.felt_at[i] - self.clock;
            past.len += 1;
        }
        past
    }

    /// `from_transcendent`: forget everything and start from a given past.
    pub fn receive(&mut self, past: &Past) {
        for i in 0..past.len {
            let slot = past.len - 1 - i;
            self.memories[slot] = past.memories[i];
            self.felt_at[slot] = past.felt_at[i].min(0.0);
        }
        self.len = past.len;
        self.next = past.len;
        self.clock = 0.0;
    }

    /// Every memory with the time it was felt, newest first.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn all(&self) -> impl Iterator<Item = (Memory, f64)> + '_ {
        self.newest_first()
            .map(|i| (self.memories[i], self.felt_at[i]))
    }

    pub fn recollect(&self, context: u8) -> Recollection {
        let mut all = Trace::default();
        let mut r = Recollection::default();
        for i in self.newest_first() {
            let m = self.memories[i];
            if m.context != context {
                continue;
            }
            let age = self.clock - self.felt_at[i];
            let felt = Trace {
                feeling: Pad::decode(m.tokens),
                weight: KARMA / (1.0 + age / 3600.0),
            };
            all = all.join(felt);
            if m.painful {
                r.pain = r.pain.join(felt);
            } else {
                r.other = r.other.join(felt);
            }
        }
        r.feeling = all.feeling;
        r.confidence = evidence(all.weight);
        r.before = evidence(r.pain.weight + r.other.weight);
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overflow_and_repeated_inheritance_keep_order_and_age() {
        let mut bank = Bank::new();
        for _ in 0..CAPACITY {
            bank.remember(Pad::default(), 1, false);
            bank.clock += 1.0;
        }
        bank.remember(Pad::new(-1.0, 0.0, 0.0), 2, true);
        bank.clock += 10.0;
        bank.inherit(2);
        assert_eq!(
            bank.recollect(1).other.weight,
            KARMA / (1.0 + 11.0 / 3600.0)
        );
        bank.clock += 3590.0;
        bank.inherit(1);
        assert_eq!(bank.recollect(1).confidence, 0.0);
        assert_eq!(bank.recollect(2).pain.weight, KARMA / 2.0);
        bank.inherit(0);
        assert_eq!(bank.recollect(2).confidence, 0.0);
    }
}
