//! `viva/experiments/module_ablation` and the plans in `viva_lab`.

use core::array;

use crate::math::exp;
use crate::memory::Past;
use crate::random::Seed;
use crate::soul::{Modules, Snapshot, Soul, Stimulus};

pub const GROUP: usize = 8;
const WHOLE: u32 = 15;
const CONTROL: u32 = WHOLE | 16;
const HEALED: u32 = WHOLE | 32;
pub const EARLY: usize = 600;
const AWAY: usize = 1200;
const RETURN: usize = 1500;
const TRAUMA: usize = 1560;

pub type Metrics = [f64; 11];
pub type Arms = [[f64; 7]; 4];
pub type Trace = [[f64; TRAUMA]; 2];
pub type View = [f32; 11];

#[derive(Clone, Copy)]
pub struct Rules {
    pub modules: Modules,
    pub harm_chance: f64,
    pub swapped: bool,
    pub rebirth: Option<usize>,
}

impl Rules {
    fn new(modules: Modules, harm_chance: f64) -> Self {
        Self {
            modules,
            harm_chance,
            swapped: false,
            rebirth: None,
        }
    }
}

#[derive(Clone, Copy)]
#[repr(u8)]
enum Event {
    Nothing,
    Hurt,
    Kind,
    Moved,
    Died,
    Reborn,
}

#[derive(Clone, Copy)]
pub struct Dweller {
    pub soul: Soul,
    pub world: Seed,
    noise_base: f64,
    pub life: u32,
    pub id: u8,
    pub place: u8,
    pub habit: f64,
    pub mood: f64,
    pub harmed_here: bool,
    pub dead: bool,
    event: Event,
}

// Integer counts may be pooled immediately. Mood must be accumulated
// separately in each dweller and only then added in ascending id order.
#[derive(Default)]
pub struct Counts {
    pub lived: u32,
    pub hostile: u32,
    pub harms: u32,
    hungry: u32,
    hostile_exits: u32,
    unharmed_exits: u32,
    pub late: u32,
    pub late_hostile: u32,
    early_hostile: u32,
    early_harms: u32,
    pub deaths: u32,
}

impl Dweller {
    /// `born`, `awaken` and `settle`. IDs start at one within each group.
    pub fn new(seed: f64, id: u8, modules: Modules) -> Self {
        let noise_base = seed * 1000.0 + id as f64;
        let mut soul = Soul::init(noise_base);
        let place = id % 4;
        soul.move_to(place, modules);
        Self {
            soul,
            world: Seed::new(seed * 1000.0 + 500.0 + id as f64),
            noise_base,
            life: 1,
            id,
            place,
            habit: 0.0,
            mood: 0.0,
            harmed_here: false,
            dead: false,
            event: Event::Nothing,
        }
    }

    /// `rebirth` keeps the world stream and uses only this soul's life count.
    fn rebirth(&mut self, modules: Modules, legacy: usize) {
        self.soul.rebirth(self.next_noise(), legacy);
        self.settle(modules);
    }

    /// `rebirth` with a past chosen by the experiment.
    pub fn reborn_with(&mut self, modules: Modules, past: &Past) {
        self.soul.reborn_with(self.next_noise(), past);
        self.settle(modules);
    }

    fn next_noise(&self) -> f64 {
        self.noise_base + self.life as f64 * 1_000_000.0
    }

    fn settle(&mut self, modules: Modules) {
        self.life += 1;
        self.place = self.id % 4;
        self.soul.move_to(self.place, modules);
        self.habit = self.soul.pad.p;
        self.harmed_here = false;
        self.dead = false;
        self.event = Event::Reborn;
    }

    fn hostile(&self, rules: &Rules) -> bool {
        (self.place >= 2) != rules.swapped
    }

    fn wander(&mut self, rules: &Rules, danger: bool, counts: &mut Counts) {
        let leave = self.world.uniform();
        let whither = self.world.uniform();
        let gap = self.habit - self.soul.pad.p;
        if leave < 0.1 / (1.0 + exp(0.0 - 20.0 * gap)) {
            if danger && self.hostile(rules) {
                counts.hostile_exits += 1;
                counts.unharmed_exits += (!self.harmed_here) as u32;
            }
            self.place = (self.place + 1 + (whither * 3.0) as u8) % 4;
            self.soul.move_to(self.place, rules.modules);
            self.harmed_here = false;
            self.event = Event::Moved;
        }
    }

    fn happen(&mut self, rules: &Rules, danger: bool, counts: &mut Counts) {
        use Stimulus::*;
        let event = self.world.uniform();
        let kind = self.world.uniform();
        let hostile = danger && self.hostile(rules);
        let chance = if hostile { rules.harm_chance } else { 0.05 };
        if event >= chance {
            return;
        }
        if hostile {
            let felt = if kind < 0.5 { Threat } else { Rejection };
            self.soul.stimulate(felt, rules.modules);
            self.soul.body.pain();
            self.harmed_here = true;
            self.event = Event::Hurt;
            counts.harms += 1;
        } else {
            let felt = if kind < 0.5 { Companionship } else { Safety };
            self.soul.stimulate(felt, rules.modules);
            self.event = Event::Kind;
        }
    }

    fn observe(&mut self, rules: &Rules, late: bool, counts: &mut Counts) {
        let mood = self.soul.pad.p;
        self.habit += (mood - self.habit) / 600.0;
        self.mood += mood;
        let hostile = self.hostile(rules);
        counts.lived += 1;
        counts.hostile += hostile as u32;
        counts.hungry += (self.soul.body.satiety < 0.3) as u32;
        counts.late += late as u32;
        counts.late_hostile += (late && hostile) as u32;
        if mood < -0.7 || self.soul.body.is_suffering() {
            counts.deaths += 1;
            if let Some(legacy) = rules.rebirth {
                self.rebirth(rules.modules, legacy);
            } else {
                self.dead = true;
                self.event = Event::Died;
            }
        }
    }

    pub fn view(&self) -> View {
        let pad = self.soul.pad;
        let body = self.soul.body;
        let here = self.soul.here();
        [
            self.place as f32,
            pad.p as f32,
            pad.a as f32,
            pad.d as f32,
            body.satiety as f32,
            body.energy as f32,
            body.rest as f32,
            here.trust() as f32,
            here.harms as f32,
            self.dead as u8 as f32,
            self.event as u8 as f32,
        ]
    }
}

/// `second` / `tick`. Snapshot all living souls before applying any events.
/// `BARDO`: whether a death can be a liberation, which depends on the glyph of
/// the last step.
fn second<const BARDO: bool>(group: &mut [Dweller], modules: Modules) {
    let mut snapshots = [Snapshot::default(); GROUP];
    for tick in 0..10 {
        let mut n = 0;
        for (slot, d) in group.iter_mut().enumerate() {
            if !d.dead {
                d.soul.step(modules);
                if BARDO && tick == 9 {
                    d.soul.see_clear_light();
                }
                if modules.resonance {
                    snapshots[n] = d.soul.snapshot(slot);
                    n += 1;
                }
            }
        }
        // `supervisor.propagate_snapshots` prepends each source's events.
        // Visiting unordered pairs high-to-low gives *both* targets their
        // sources in descending order, with one symmetric score per pair.
        for i in (1..n).rev() {
            let a = snapshots[i];
            for &b in snapshots[..i].iter().rev() {
                let intensity = a.intensity(b);
                if intensity > 0.5 {
                    group[a.slot].soul.resonate(b, intensity);
                    group[b.slot].soul.resonate(a, intensity);
                }
            }
        }
    }
}

pub fn field_second<const BARDO: bool>(
    group: &mut [Dweller],
    rules: &Rules,
    danger: bool,
    late: bool,
    counts: &mut Counts,
) {
    for d in group.iter_mut() {
        d.event = Event::Nothing;
        if !d.dead {
            d.wander(rules, danger, counts);
            d.happen(rules, danger, counts);
        }
    }
    second::<BARDO>(group, rules.modules);
    for d in group {
        if !d.dead {
            d.observe(rules, late, counts);
        }
    }
}

/// Interactive fields use the same transition, without a scheduled end to danger.
pub fn advance(dwellers: &mut [Dweller], rules: &Rules, seconds: u32) {
    for group in dwellers.chunks_mut(GROUP) {
        for _ in 0..seconds {
            field_second::<false>(group, rules, true, false, &mut Counts::default());
        }
    }
}

/// Start the afterlife arm for *everyone*, including first-life survivors.
pub fn next_life(dwellers: &mut [Dweller], rules: &mut Rules, swapped: bool, legacy: usize) {
    rules.swapped = swapped;
    rules.rebirth = Some(legacy);
    for d in dwellers {
        d.rebirth(rules.modules, legacy);
        d.mood = 0.0;
    }
}

pub fn field<const BARDO: bool>(
    group: &mut [Dweller],
    rules: &Rules,
    seconds: usize,
    danger_ends: bool,
) -> Counts {
    let mut counts = Counts::default();
    for now in 1..=seconds {
        let late = now * 2 > seconds;
        field_second::<BARDO>(group, rules, !(late && danger_ends), late, &mut counts);
        if now == EARLY {
            counts.early_hostile = counts.hostile;
            counts.early_harms = counts.harms;
        }
    }
    counts
}

pub fn settlers<const N: usize>(seed: f64, modules: Modules) -> [Dweller; N] {
    array::from_fn(|i| Dweller::new(seed, (i + 1) as u8, modules))
}

pub fn mood(group: &[Dweller]) -> f64 {
    group.iter().fold(0.0, |sum, d| d.mood + sum)
}

/// `observed`: an unobserved fraction is absent, not zero. The JS bridge
/// omits its pair; no defined metric in these plans can be NaN.
fn observed(part: u32, whole: u32) -> f64 {
    if whole == 0 {
        f64::NAN
    } else {
        part as f64 / whole as f64
    }
}

pub fn trauma_trace(seed: f64, modules: Modules, hurt: bool) -> Trace {
    let mut group = settlers::<4>(seed + 500_000.0, modules);
    for d in &mut group {
        d.soul.move_to(1, modules);
    }
    for _ in 0..120 {
        second::<false>(&mut group, modules);
    }
    let mut trace = [[0.0; TRAUMA]; 2];
    for now in 1..=TRAUMA {
        match now {
            1 | 3 | 5 if hurt => group[0].soul.stimulate(Stimulus::NearDeath, modules),
            AWAY | RETURN => {
                for d in &mut group {
                    d.soul.move_to((now == RETURN) as u8, modules);
                }
            }
            _ => {}
        }
        second::<false>(&mut group, modules);
        trace[0][now - 1] = group[0].soul.pad.p + 0.0;
        trace[1][now - 1] = group[1..].iter().fold(0.0, |sum, d| d.soul.pad.p + sum) / 3.0;
    }
    trace
}

fn trauma(seed: f64, modules: Modules) -> [f64; 4] {
    let hurt = trauma_trace(seed, modules, true);
    let spared = trauma_trace(seed, modules, false);
    let mut recovery = 0.0;
    let mut lasting = 0.0;
    let mut contagion = 0.0;
    let mut echo = 0.0;
    for i in 0..AWAY {
        let gap = spared[0][i] - hurt[0][i];
        if gap.abs() > 0.05 {
            recovery = (i + 1) as f64;
        }
        lasting += gap;
        contagion += spared[1][i] - hurt[1][i];
    }
    for i in RETURN..TRAUMA {
        echo += spared[0][i] - hurt[0][i];
    }
    [
        recovery,
        lasting / AWAY as f64,
        contagion / AWAY as f64,
        echo / (TRAUMA - RETURN) as f64,
    ]
}

fn measure(seed: f64, rules: Rules, seconds: usize, danger_ends: bool) -> Metrics {
    let mut group = settlers::<GROUP>(seed, rules.modules);
    let c = field::<false>(&mut group, &rules, seconds, danger_ends);
    let lived = c.lived as f64;
    let [recovery, lasting, contagion, echo] = trauma(seed, rules.modules);
    [
        lived / (GROUP * seconds) as f64,
        c.hostile as f64 / lived,
        c.harms as f64 * 3600.0 / lived,
        c.hungry as f64 / lived,
        mood(&group) / lived,
        observed(c.unharmed_exits, c.hostile_exits),
        observed(c.late_hostile, c.late),
        recovery,
        lasting,
        contagion,
        echo,
    ]
}

pub fn healing_modules(condition: u32) -> Modules {
    Modules::new(match condition {
        0 => WHOLE,
        1 => HEALED,
        _ => CONTROL,
    })
}

pub fn healing_run(world: u32, condition: u32, seed: f64) -> Metrics {
    let harm = if matches!(world, 1 | 3) { 0.01 } else { 0.05 };
    measure(
        seed,
        Rules::new(healing_modules(condition), harm),
        3600,
        matches!(world, 2 | 3),
    )
}

pub fn modules_run(condition: u32, seed: f64) -> Metrics {
    let bits = if condition < 16 { condition } else { CONTROL };
    measure(seed, Rules::new(Modules::new(bits), 0.05), 1800, false)
}

/// `inheritance.plan` and the field of `lives`: the whole soul, healing on.
pub fn healed_rules() -> Rules {
    Rules::new(Modules::new(HEALED), 0.05)
}

pub fn lives_run(seed: f64) -> Arms {
    let rules = healed_rules();
    let mut first = settlers::<GROUP>(seed, rules.modules);
    field::<false>(&mut first, &rules, 1800, false);
    // `arms` / `afterlife`: same, swapped; in each, empty then inherited.
    array::from_fn(|arm| {
        let mut group = first;
        let mut rules = rules;
        next_life(&mut group, &mut rules, arm >= 2, [0, 32][arm % 2]);
        let c = field::<false>(&mut group, &rules, 1800, false);
        let lived = c.lived as f64;
        let newcomer = (GROUP * EARLY) as f64;
        [
            c.early_hostile as f64 / newcomer,
            c.early_harms as f64 * 3600.0 / newcomer,
            c.hostile as f64 / lived,
            c.late_hostile as f64 / c.late as f64,
            c.harms as f64 * 3600.0 / lived,
            c.deaths as f64 * 3600.0 / lived,
            mood(&group) / lived,
        ]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_hostile_exit_is_not_a_zero_share() {
        // protocol.measure(Plan(1, 1, 1, 8, False, 0.05), 1, modules_of(0))
        let results = measure(1.0, Rules::new(Modules::new(0), 0.05), 1, false);
        assert_eq!(results[4], 0.02015660239051838);
        assert!(results[5].is_nan());
        assert_eq!(results[6], 0.5);
        assert_eq!(results[7], 57.0);
        assert_eq!(results[9], 0.0);
    }
}
