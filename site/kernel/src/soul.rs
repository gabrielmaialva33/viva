//! `soul.init`, `advance`, `heir` and the PAD path through `viva_emotion`.

use crate::DT;
use crate::body::Body;
use crate::math::{exp, sqrt_dt};
use crate::memory::{Bank, Past, Place, Recollection};
use crate::random::Seed;

#[derive(Clone, Copy)]
pub struct Modules {
    memory: bool,
    body: bool,
    pub resonance: bool,
    cusp: bool,
    place_blind: bool,
    healing: bool,
    diffusion: f64,
    fade: f64,
}

impl Modules {
    /// The low four bits are exactly the index in `protocol.conditions`.
    pub fn new(bits: u32) -> Self {
        Self {
            memory: bits & 8 != 0,
            body: bits & 4 != 0,
            resonance: bits & 2 != 0,
            cusp: bits & 1 != 0,
            place_blind: bits & 16 != 0,
            healing: bits & 32 != 0,
            diffusion: 0.05 * sqrt_dt(),
            fade: exp(0.0 - DT / 600.0),
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct Pad {
    pub p: f64,
    pub a: f64,
    pub d: f64,
}

impl Pad {
    pub fn new(p: f64, a: f64, d: f64) -> Self {
        Self {
            p: p.clamp(-1.0, 1.0),
            a: a.clamp(-1.0, 1.0),
            d: d.clamp(-1.0, 1.0),
        }
    }

    pub fn lerp(self, to: Self, t: f64) -> Self {
        let inv = 1.0 - t;
        Self::new(
            self.p * inv + to.p * t,
            self.a * inv + to.a * t,
            self.d * inv + to.d * t,
        )
    }

    /// `pad_glyph.encode`: the fourth token is needed only for resonance.
    pub fn tokens(self) -> [u8; 3] {
        [token(self.p), token(self.a), token(self.d)]
    }

    pub fn decode([p, a, d]: [u8; 3]) -> Self {
        fn component(t: u8) -> f64 {
            match t {
                0 => -1.0,
                255 => 1.0,
                _ => (t as f64 - 127.0) * 2.0 / 255.0,
            }
        }
        Self {
            p: component(p),
            a: component(a),
            d: component(d),
        }
    }

    /// `evolve_emotional` / `dynamics.tick_with_noise`: add diffusion
    /// before clipping. Preserve both multiplications in each drift term.
    fn evolve(self, target: Pad, m: Modules, noise: &mut Seed) -> Self {
        let decay = 0.1 * (1.0 - 0.5 * self.a.abs());
        let dp = decay * (target.p - self.p) * DT + (0.0 * self.a + 0.05 * self.d) * DT;
        let da = decay * (target.a - self.a) * DT + 0.0 * self.p * DT;
        let dd = decay * (target.d - self.d) * DT + -0.03 * self.a * DT;
        let next = Self::new(
            (self.p + dp) + m.diffusion * noise.normal(),
            (self.a + da) + m.diffusion * noise.normal(),
            (self.d + dd) + m.diffusion * noise.normal(),
        );
        if m.cusp && next.d < -0.3 && next.p < -0.5 {
            let alpha = -2.5 * next.a;
            let disc = -4.0 * (alpha * alpha * alpha) - 27.0 * (next.p * next.p);
            if alpha < 0.0 && disc > 0.0 {
                return Self::new(-next.p * 0.7, next.a * 0.8, next.d + 0.2);
            }
        }
        next
    }
}

/// `pad_glyph.encode`.
fn glyph(pad: Pad) -> [u8; 4] {
    let [p, a, d] = pad.tokens();
    let magnitude = (pad.p.abs() + pad.a.abs() + pad.d.abs()) / 3.0;
    [p, a, d, token(magnitude)]
}

/// `pad_glyph.neutral_tokens`. The bardo asks for a similarity above 0.9, and
/// with four tokens that is all of them.
const CLEAR_LIGHT: [u8; 4] = [127; 4];

fn token(value: f64) -> u8 {
    // PAD is already clamped. Use Wasm's integer truncation without
    // saturating to a byte a second time.
    (((value + 1.0) / 2.0) * 255.0) as i32 as u8
}

pub enum Stimulus {
    Threat,
    Rejection,
    Companionship,
    Safety,
    NearDeath,
}

#[derive(Clone, Copy)]
pub struct Soul {
    pub pad: Pad,
    pub body: Body,
    pub noise: Seed,
    pub places: [Place; 4],
    pub context: u8,
    pub recollection: Recollection,
    pub bank: Bank,
    /// Memories made in this life: its karma is zero only without any.
    pub made: u32,
    /// `clear_light_proximity`, compared with the threshold of the bardo.
    pub clear_light: bool,
}

impl Soul {
    pub fn init(seed: f64) -> Self {
        Self {
            pad: Pad::default(),
            body: Body::new(),
            noise: Seed::new(seed),
            places: [Place::default(); 4],
            context: 0,
            recollection: Recollection::default(),
            bank: Bank::new(),
            made: 0,
            clear_light: false,
        }
    }

    /// `heir` then `init`; the caller will settle the heir in its home place.
    pub fn rebirth(&mut self, seed: f64, legacy: usize) {
        self.bank.inherit(legacy);
        if legacy == 0 {
            self.places = [Place::default(); 4];
        }
        self.awaken(seed);
    }

    fn awaken(&mut self, seed: f64) {
        self.pad = Pad::default();
        self.body = Body::new();
        self.noise = Seed::new(seed);
        self.made = 0;
        self.clear_light = false;
    }

    /// `inheritance.own_past`.
    pub fn leave(&self) -> Past {
        self.bank.leave(self.places)
    }

    /// The same as `rebirth`, with a past that need not be her own.
    pub fn reborn_with(&mut self, seed: f64, past: &Past) {
        self.bank.receive(past);
        self.places = past.places;
        self.awaken(seed);
    }

    /// `memory.update_clear_light`. Gleam does it in every step, but a death
    /// only reads the last one, before resonance moves the mood again.
    pub fn see_clear_light(&mut self) {
        self.clear_light = glyph(self.pad) == CLEAR_LIGHT;
    }

    /// `soul.death_state` and `bardo.process_chikhai`: whether she recognizes
    /// the clear light with no karma left, and does not come back.
    pub fn is_liberated(&self) -> bool {
        let dying = Pad::new(self.pad.p - 0.4, self.pad.a + 0.8, self.pad.d - 0.4);
        self.made == 0 && (self.clear_light || glyph(dying) == CLEAR_LIGHT)
    }

    pub fn here(&self) -> &Place {
        &self.places[self.context as usize]
    }

    /// `Enter` and `move_to` (blindness changes context, not food).
    pub fn move_to(&mut self, place: u8, m: Modules) {
        self.body.food = place % 2 == 1;
        self.context = if m.place_blind { 0 } else { place };
        if m.memory {
            self.recollection = self.bank.recollect(self.context);
        }
    }

    pub fn stimulate(&mut self, stimulus: Stimulus, m: Modules) {
        use Stimulus::*;
        let (p, a, d) = match stimulus {
            Threat => (-0.2, 0.5, -0.2),
            Rejection => (-0.3, 0.2, -0.2),
            Companionship => (0.2, 0.1, 0.0),
            Safety => (0.1, -0.2, 0.1),
            NearDeath => (-0.4, 0.8, -0.4),
        };
        self.pad = Pad::new(
            self.pad.p + p * 0.8,
            self.pad.a + a * 0.8,
            self.pad.d + d * 0.8,
        );
        let painful = p < 0.0;
        if m.memory {
            self.recollection = self.bank.recollect(self.context);
            self.bank.remember(self.pad, self.context, painful);
            self.made += 1;
        }
        if painful {
            self.places[self.context as usize].hurt();
        }
    }

    pub fn step(&mut self, m: Modules) {
        self.body.live();
        let mut target = Pad {
            p: 0.1,
            a: 0.05,
            d: 0.1,
        };
        if m.body {
            let offset = self.body.to_pad_delta();
            target.p += offset.p;
            target.a += offset.a;
            target.d += offset.d;
        }
        if m.memory {
            target = self
                .recollection
                .remember_into(target, self.here(), m.healing);
            self.recollection.fade(m.fade);
            self.bank.clock += DT;
        }
        self.pad = self.pad.evolve(target, m, &mut self.noise);
        self.places[self.context as usize].stay();
    }

    // Not a call to `glyph`: that made the browser 4% slower.
    pub fn snapshot(&self, slot: usize) -> Snapshot {
        let [p, a, d] = self.pad.tokens();
        let magnitude = (self.pad.p.abs() + self.pad.a.abs() + self.pad.d.abs()) / 3.0;
        Snapshot {
            slot,
            glyph: [p, a, d, token(magnitude)],
            arousal: self.pad.a,
        }
    }

    /// `resonance.apply_resonance` followed by `advance(Delta)`; the
    /// subtraction and addition are real roundings, not an assignment.
    #[cold]
    pub fn resonate(&mut self, source: Snapshot, intensity: f64) {
        let [p, a, d, _] = source.glyph;
        let from = Pad::decode([p, a, d]);
        let scale = intensity * 0.5 * 0.1;
        let old = self.pad;
        let next = Pad::new(
            old.p + (from.p - old.p) * scale,
            old.a + (from.a - old.a) * scale,
            old.d + (from.d - old.d) * scale,
        );
        self.pad = Pad::new(
            old.p + (next.p - old.p),
            old.a + (next.a - old.a),
            old.d + (next.d - old.d),
        );
    }
}

#[derive(Clone, Copy, Default)]
pub struct Snapshot {
    pub slot: usize,
    glyph: [u8; 4],
    arousal: f64,
}

impl Snapshot {
    /// `viva_glyph.similarity` and `resonance.calculate_resonance`.
    pub fn intensity(self, other: Self) -> f64 {
        // Parallel byte comparisons. Adding 127 sets the high bit for
        // nonzero low bits without a carry into the neighbouring token.
        let diff = u32::from_le_bytes(self.glyph) ^ u32::from_le_bytes(other.glyph);
        let unequal = ((diff & 0x7f7f_7f7f) + 0x7f7f_7f7f) | diff;
        let matches = (!unequal & 0x8080_8080).count_ones();
        // Even maximum arousal can't raise one matching token above 0.5.
        if matches < 2 {
            return 0.0;
        }
        let amp = (self.arousal + other.arousal) / 2.0;
        (matches as f64 / 4.0 * (1.0 + amp)).min(1.0)
    }
}
