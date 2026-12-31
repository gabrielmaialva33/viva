//! Complete state and random streams at the turning points of a seed, as text.
//! `test/inheritance_trace.gleam` writes the same lines on the BEAM, so any
//! difference shows up as the first line where the two files part. Floats are
//! written as their 64 bits.

use std::fmt::Write;
use std::string::String;

use crate::body::Activity;
use crate::inheritance::{Arm, Probe};
use crate::memory::{CAPACITY, Memory, Past, Place, Trace as Felt};
use crate::protocol::Dweller;
use crate::random::Seed;
use crate::soul::Pad;

#[derive(Default)]
pub struct Trace {
    pub text: String,
}

impl Trace {
    fn word(&mut self, value: impl std::fmt::Display) {
        write!(self.text, " {value}").unwrap();
    }

    fn floats(&mut self, values: &[f64]) {
        for value in values {
            write!(self.text, " {:016x}", value.to_bits()).unwrap();
        }
    }

    fn pad(&mut self, pad: Pad) {
        self.floats(&[pad.p, pad.a, pad.d]);
    }

    fn felt(&mut self, felt: Felt) {
        self.pad(felt.feeling);
        self.floats(&[felt.weight]);
    }

    fn stream(&mut self, seed: Seed) {
        self.word(seed.a);
        self.word(seed.b);
    }

    fn places(&mut self, places: &[Place; 4]) {
        for place in places {
            self.word(place.harms);
            self.floats(&[place.exposure, place.exposure_at_harm]);
        }
    }

    fn memories(&mut self, memories: impl Iterator<Item = (Memory, f64)>) {
        for (m, felt_at) in memories {
            let [p, a, d] = m.tokens;
            let (place, pain) = (m.context, m.painful as u8);
            write!(self.text, " {p},{a},{d},{place},{pain}").unwrap();
            self.floats(&[felt_at]);
        }
    }

    /// `newborn`: before she enters her first place, which here is one step.
    fn soul(&mut self, point: &str, d: &Dweller, newborn: bool) {
        let soul = &d.soul;
        self.text.push_str(point);
        self.word(d.id);
        self.word(d.life);
        self.pad(soul.pad);
        let body = soul.body;
        self.floats(&[body.energy, body.satiety, body.rest, body.stress]);
        self.word(match body.activity {
            Activity::Awake => "awake",
            Activity::Foraging => "foraging",
            Activity::Sleeping => "sleeping",
        });
        self.stream(soul.noise);
        // Gleam counts the ones still in the bank.
        self.word(soul.made.min(CAPACITY as u32));
        self.word(soul.clear_light as u8);
        self.floats(&[soul.bank.clock]);
        self.places(&soul.places);
        self.memories(soul.bank.all());
        if !newborn {
            self.word(body.food as u8);
            self.word(soul.context);
            let r = soul.recollection;
            if r.confidence == 0.0 {
                self.word("none");
            } else {
                self.pad(r.feeling);
                self.floats(&[r.confidence]);
                self.felt(r.pain);
                self.felt(r.other);
            }
        }
        self.text.push('\n');
    }

    fn group(&mut self, point: &str, group: &[Dweller]) {
        for d in group {
            // Gleam moves a liberated soul once more, but she is never read.
            if d.dead && point == "second" {
                writeln!(self.text, "gone {}", d.id).unwrap();
                continue;
            }
            write!(self.text, "field {} {}", d.id, d.place).unwrap();
            self.word(d.dead as u8);
            self.word(d.harmed_here as u8);
            self.floats(&[d.habit, d.mood]);
            self.stream(d.world);
            self.text.push('\n');
            self.soul(point, d, false);
        }
    }
}

impl Probe for Trace {
    fn first_life(&mut self, group: &[Dweller]) {
        self.group("first", group);
    }

    fn condition(&mut self, swapped: bool, arm: Arm, pasts: &[Past]) {
        let world = if swapped { "swapped" } else { "same" };
        writeln!(self.text, "condition {world} {}", arm.name()).unwrap();
        for past in pasts {
            self.text.push_str("past");
            self.places(&past.places);
            let memories = past.memories.into_iter().zip(past.felt_at);
            self.memories(memories.take(past.len));
            self.text.push('\n');
        }
    }

    fn death(&mut self, dweller: &Dweller) {
        self.soul("death", dweller, false);
    }

    fn birth(&mut self, reborn: Option<&Dweller>) {
        match reborn {
            Some(d) => self.soul("birth", d, true),
            None => self.text.push_str("liberated\n"),
        }
    }

    fn second_life(&mut self, group: &[Dweller]) {
        self.group("second", group);
    }
}
