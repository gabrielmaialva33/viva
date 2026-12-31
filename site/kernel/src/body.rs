//! `viva/embodied/embodiment` with the default metabolism and binary food supply.

use crate::DT;
use crate::soul::Pad;

const ENERGY_DECAY: f64 = 0.001;
const SATIETY_DECAY: f64 = 0.0005;
const REST_DECAY: f64 = 0.0002;

#[derive(Clone, Copy)]
pub enum Activity {
    Awake,
    Foraging,
    Sleeping,
}

#[derive(Clone, Copy)]
pub struct Body {
    pub energy: f64,
    pub satiety: f64,
    pub rest: f64,
    pub stress: f64,
    pub activity: Activity,
    pub food: bool,
}

impl Body {
    pub fn new() -> Self {
        Self {
            energy: 0.8,
            satiety: 0.8,
            rest: 0.8,
            stress: 0.0,
            activity: Activity::Awake,
            food: true,
        }
    }

    /// `apply_stimulus(Pain(0.1))`; the trauma protocol has no body pain.
    pub fn pain(&mut self) {
        self.energy = (self.energy - 0.1 * 0.1).max(0.0);
        self.stress = (self.stress + 0.1 * 0.2).min(1.0);
    }

    fn choose_activity(&self) -> Activity {
        use Activity::*;
        let vigor = self.energy.min(self.rest);
        match self.activity {
            Sleeping if vigor < 0.9 && self.satiety > 0.1 => Sleeping,
            Foraging if vigor < 0.4 && self.satiety > 0.4 => Sleeping,
            Foraging if self.satiety < 0.9 => Foraging,
            _ if self.satiety < 0.4 && (self.satiety <= vigor || self.satiety <= 0.1) => Foraging,
            _ if vigor < 0.4 => Sleeping,
            _ => Awake,
        }
    }

    /// `live`: choose and act before `tick_for` charges the metabolism.
    pub fn live(&mut self) {
        self.activity = self.choose_activity();
        match self.activity {
            Activity::Awake => {}
            Activity::Foraging => {
                if self.food {
                    self.satiety = (self.satiety + SATIETY_DECAY * 20.0 * DT).min(1.0);
                }
                self.energy = (self.energy - ENERGY_DECAY * DT).max(0.0);
            }
            Activity::Sleeping => {
                let wanted = (ENERGY_DECAY * 10.0 * DT).min(1.0 - self.energy);
                let gained = wanted.min(self.satiety / 0.5);
                self.energy += gained;
                self.satiety = (self.satiety - gained * 0.5).max(0.0);
                self.rest = (self.rest + REST_DECAY * 40.0 * DT).min(1.0);
            }
        }
        self.energy = (self.energy - ENERGY_DECAY * DT).max(0.0);
        self.satiety = (self.satiety - SATIETY_DECAY * DT).max(0.0);
        self.rest = (self.rest - REST_DECAY * DT).max(0.0);
        let unmet = self.below(0.3);
        let rate = if unmet > 0.0 { unmet * 0.01 } else { -0.005 };
        self.stress = (self.stress + rate * DT).clamp(0.0, 1.0);
    }

    fn below(&self, threshold: f64) -> f64 {
        ((self.energy < threshold) as u8
            + (self.satiety < threshold) as u8
            + (self.rest < threshold) as u8) as f64
    }

    fn wellbeing(&self) -> f64 {
        let needs = (self.energy + self.satiety + self.rest) / 3.0;
        (needs - self.stress * 0.5).max(0.0)
    }

    pub fn is_suffering(&self) -> bool {
        self.stress > 0.7 && self.wellbeing() < 0.3
    }

    pub fn to_pad_delta(self) -> Pad {
        Pad {
            p: (self.wellbeing() - 0.5) * 0.4,
            a: self.stress * 0.3 - (1.0 - self.rest) * 0.2,
            d: 0.0 - self.below(0.2) * 0.1,
        }
    }
}
