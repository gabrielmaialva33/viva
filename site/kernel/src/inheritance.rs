//! `viva/experiments/inheritance`: every arm of a seed continues from one
//! first life and differs only in the past handed over at each death.
//!
//! The Creator is not here. It would only give a newborn the glyphs that
//! others left, and no memory of this protocol is strong enough to be left
//! (see `memory::KARMA`). Its registry of lives is never read.

use core::array;

use crate::memory::Past;
use crate::protocol::{self, Counts, Dweller, EARLY, GROUP, Rules};
use crate::random::Seed;

#[derive(Clone, Copy, PartialEq)]
pub enum Arm {
    Empty,
    Own,
    Other,
    Shuffled,
    Places,
}

pub const ARMS: [Arm; 5] = [Arm::Empty, Arm::Own, Arm::Other, Arm::Shuffled, Arm::Places];

impl Arm {
    pub fn name(self) -> &'static str {
        match self {
            Arm::Empty => "empty",
            Arm::Own => "own",
            Arm::Other => "other",
            Arm::Shuffled => "shuffled",
            Arm::Places => "places",
        }
    }
}

/// Added to the seed of a soul. Noise uses 0 and the world uses 500.
const SHUFFLE_STREAM: f64 = 700.0;

/// In the order of the CSV. The last one exists only after a shuffle.
pub const METRICS: [&str; 11] = [
    "early_hostile_share",
    "early_harms_per_hour",
    "hostile_share",
    "late_hostile_share",
    "harms_per_hour",
    "deaths_per_hour",
    "mood",
    "early_deaths",
    "liberated",
    "inherited_memories",
    "moved_memories",
];

#[derive(Clone, Copy)]
pub struct Run {
    pub swapped: bool,
    pub arm: Arm,
    values: [f64; 10],
    moved: Option<f64>,
}

impl Run {
    pub fn metrics(&self) -> impl Iterator<Item = (&'static str, f64)> + '_ {
        METRICS
            .into_iter()
            .zip(self.values.into_iter().chain(self.moved))
    }
}

/// What a test can look at while a seed runs. The empty one costs nothing.
pub trait Probe {
    fn first_life(&mut self, _group: &[Dweller]) {}
    fn condition(&mut self, _swapped: bool, _arm: Arm, _pasts: &[Past]) {}
    fn death(&mut self, _dweller: &Dweller) {}
    fn birth(&mut self, _reborn: Option<&Dweller>) {}
    fn second_life(&mut self, _group: &[Dweller]) {}
}

impl Probe for () {}

/// `bequests`: the past of each soul, in the order of the group.
fn bequests(own: &[Past; GROUP], arm: Arm, seed: f64) -> [Past; GROUP] {
    array::from_fn(|i| match arm {
        Arm::Empty => Past::NONE,
        Arm::Own => own[i],
        // Four souls ahead, so born in the same place.
        Arm::Other => own[(i + GROUP / 2) % GROUP],
        Arm::Shuffled => shuffle(
            own[i],
            Seed::new(seed * 1000.0 + SHUFFLE_STREAM + (i + 1) as f64),
        ),
        Arm::Places => Past { len: 0, ..own[i] },
    })
}

/// `random.shuffle` over the contexts alone.
fn shuffle(mut past: Past, mut stream: Seed) -> Past {
    for i in (1..past.len).rev() {
        let j = stream.below(i as u64 + 1) as usize;
        let context = past.memories[i].context;
        past.memories[i].context = past.memories[j].context;
        past.memories[j].context = context;
    }
    past
}

/// `passage`: she stays dead when liberated.
fn passage(d: &mut Dweller, rules: &Rules, past: &Past, probe: &mut impl Probe) {
    probe.death(d);
    d.dead = d.soul.is_liberated();
    if !d.dead {
        d.reborn_with(rules.modules, past);
    }
    probe.birth((!d.dead).then_some(d));
}

/// `afterlife` and `afterlife_metrics`.
fn second_life(
    group: &mut [Dweller; GROUP],
    rules: &Rules,
    pasts: &[Past; GROUP],
    seconds: usize,
    probe: &mut impl Probe,
) -> [f64; 9] {
    for (d, past) in group.iter_mut().zip(pasts) {
        passage(d, rules, past, probe);
        d.mood = 0.0;
    }
    let mut counts = Counts::default();
    let [mut lived, mut hostile, mut harms, mut deaths] = [0; 4];
    for now in 1..=seconds {
        let gone = array::from_fn::<_, GROUP, _>(|i| group[i].dead);
        protocol::field_second::<true>(group, rules, true, now * 2 > seconds, &mut counts);
        if now == EARLY {
            [lived, hostile, harms, deaths] =
                [counts.lived, counts.hostile, counts.harms, counts.deaths];
        }
        for (i, d) in group.iter_mut().enumerate() {
            if d.dead && !gone[i] {
                passage(d, rules, &pasts[i], probe);
            }
        }
    }
    [
        ratio(hostile as f64, lived),
        ratio(harms as f64 * 3600.0, lived),
        ratio(counts.hostile as f64, counts.lived),
        ratio(counts.late_hostile as f64, counts.late),
        ratio(counts.harms as f64 * 3600.0, counts.lived),
        ratio(counts.deaths as f64 * 3600.0, counts.lived),
        ratio(protocol::mood(group), counts.lived),
        deaths as f64,
        group.iter().filter(|d| d.dead).count() as f64,
    ]
}

fn ratio(part: f64, whole: u32) -> f64 {
    if whole == 0 { 0.0 } else { part / whole as f64 }
}

/// One seed: a first life, then a second one in every condition, in the order
/// of `conditions`.
pub fn run(seed: f64, seconds: usize, probe: &mut impl Probe) -> [Run; 10] {
    let mut rules = protocol::healed_rules();
    let mut first: [Dweller; GROUP] = protocol::settlers(seed, rules.modules);
    protocol::field::<true>(&mut first, &rules, seconds, false);
    probe.first_life(&first);
    let own = array::from_fn(|i| first[i].soul.leave());
    array::from_fn(|condition| {
        let arm = ARMS[condition % ARMS.len()];
        rules.swapped = condition >= ARMS.len();
        let pasts = bequests(&own, arm, seed);
        probe.condition(rules.swapped, arm, &pasts);

        let mut group = first;
        let lived = second_life(&mut group, &rules, &pasts, seconds, probe);
        probe.second_life(&group);

        let given: usize = pasts.iter().map(|p| p.len).sum();
        let mut values = [0.0; 10];
        values[..9].copy_from_slice(&lived);
        values[9] = given as f64 / GROUP as f64;
        Run {
            swapped: rules.swapped,
            arm,
            values,
            moved: (arm == Arm::Shuffled && given > 0)
                .then(|| moved(&own, &pasts) as f64 / given as f64),
        }
    })
}

/// Memories that a shuffle gave to another place.
fn moved(own: &[Past], shuffled: &[Past]) -> usize {
    own.iter()
        .zip(shuffled)
        .flat_map(|(a, b)| a.memories[..a.len].iter().zip(&b.memories))
        .filter(|(a, b)| a.context != b.context)
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same case as `a_liberated_soul_does_not_come_back_test`.
    #[test]
    fn a_liberated_soul_stays_out_of_the_field() {
        let rules = protocol::healed_rules();
        let mut group: [Dweller; GROUP] = protocol::settlers(77.0, rules.modules);
        for d in &mut group {
            d.soul.made = 1;
            d.soul.clear_light = true; // with karma left: a vow to return
        }
        group[0].soul.made = 0;
        let pasts = [Past::NONE; GROUP];
        let values = second_life(&mut group, &rules, &pasts, 600, &mut ());
        assert_eq!(values[8], 1.0);
        assert!(group[0].dead && group[0].life == 1 && group[0].mood == 0.0);
        assert!(group[1..].iter().all(|d| !d.dead && d.life >= 2));
    }

    #[test]
    fn nobody_left_is_a_zero_and_not_a_nan() {
        let rules = protocol::healed_rules();
        let mut group: [Dweller; GROUP] = protocol::settlers(1.0, rules.modules);
        for d in &mut group {
            d.soul.clear_light = true;
        }
        let pasts = [Past::NONE; GROUP];
        let values = second_life(&mut group, &rules, &pasts, 600, &mut ());
        assert_eq!(values, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8.0]);
    }
}
