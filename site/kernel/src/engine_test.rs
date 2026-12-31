//! The contract of `ENGINE` in a native build: the files that `test/engine.mjs`
//! checks in Node and in the browsers. See there for the format.

use std::vec::Vec;

use crate::math::{exp, log, sqrt_dt};
use crate::protocol::{self, Dweller, GROUP, Rules};
use crate::soul::Modules;

const MATH: &str = include_str!("../test/math.txt");
const LIVES: &str = include_str!("../test/lives.txt");

/// One value for all of them: WebAssembly leaves the sign open.
const NAN: u64 = 0x7ff8_0000_0000_0000;

struct Digest(u32, u32);

impl Digest {
    fn new() -> Self {
        Self(0x811c9dc5, 0x9747b28c)
    }

    fn add(&mut self, x: f64) {
        let bits = if x.is_nan() { NAN } else { x.to_bits() };
        for word in [bits as u32, (bits >> 32) as u32] {
            self.0 = (self.0 ^ word).wrapping_mul(0x01000193);
            self.0 ^= self.0 >> 13;
            self.1 = (self.1 ^ word).wrapping_mul(0x5bd1e995);
            self.1 ^= self.1 >> 15;
        }
    }

    fn value(&self) -> u64 {
        (self.0 as u64) << 32 | self.1 as u64
    }
}

fn sweep(name: &str, count: usize) -> u64 {
    let mut state = 0u32;
    let mut word = || {
        state = state.wrapping_add(0x9e3779b9);
        let t = (state ^ (state >> 16)).wrapping_mul(0x21f0aaad);
        let t = (t ^ (t >> 15)).wrapping_mul(0x735a2d97);
        t ^ (t >> 15)
    };
    let mut sum = Digest::new();
    for i in 0..count {
        let (high, low) = (word() >> 5, word() >> 6);
        let u = (high as f64 * 67108864.0 + low as f64) / 9007199254740992.0;
        sum.add(match (name, i % 8) {
            ("exp", _) => exp((u - 0.5) * (1u32 << (i % 12)) as f64),
            (_, 0..3) => log(u),
            (_, 3) => log(1.0 + (u - 0.5) / (1u64 << ((i >> 3) % 32)) as f64),
            (_, 4) => log(u * f64::from_bits(1 << 34)), // 2^-1040
            (_, 5) => log(u * f64::from_bits(2023 << 52)), // 2^1000
            (_, 6) => log(u * 8.0),
            (_, _) => log(u * 1024.0),
        });
    }
    sum.value()
}

fn hex(text: &str) -> u64 {
    u64::from_str_radix(text, 16).unwrap()
}

fn lines(text: &str) -> impl Iterator<Item = Vec<&str>> {
    let lines = text
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'));
    lines.map(|line| line.split(' ').collect())
}

#[test]
fn exp_and_log_are_the_nearest_doubles() {
    for cells in lines(MATH) {
        match cells[..] {
            ["exp", x, y] => assert_eq!(exp(f64::from_bits(hex(x))).to_bits(), hex(y), "exp {x}"),
            ["log", x, y] => assert_eq!(log(f64::from_bits(hex(x))).to_bits(), hex(y), "log {x}"),
            [name, n, sum] => assert_eq!(sweep(&name[..3], n.parse().unwrap()), hex(sum), "{name}"),
            _ => panic!("{cells:?}"),
        }
    }
    assert_eq!(sqrt_dt().to_bits(), crate::DT.sqrt().to_bits());
}

/// A field as `wasm.rs` makes it, seen once a minute.
fn field(seed: i64, souls: usize, seconds: u32, legacy: i64, sum: &mut Digest) {
    let modules = Modules::new(0b101111);
    let rules = Rules {
        modules,
        harm_chance: 0.05,
        swapped: false,
        rebirth: (legacy >= 0).then_some(legacy as usize),
    };
    let group = |i| (seed + (i / GROUP) as i64) as f64;
    let soul = |i| Dweller::new(group(i), (i % GROUP + 1) as u8, modules);
    let mut dwellers: Vec<Dweller> = (0..souls).map(soul).collect();
    for _ in 0..seconds / 60 {
        protocol::advance(&mut dwellers, &rules, 60);
        for value in dwellers.iter().flat_map(|d| d.view()) {
            sum.add(value as f64);
        }
    }
}

#[test]
fn whole_lives_are_the_same() {
    for cells in lines(LIVES) {
        let (expected, args) = cells[1..].split_last().unwrap();
        if cells[0] == "engine" {
            assert_eq!(expected.parse(), Ok(crate::ENGINE));
            continue;
        }
        let args: Vec<i64> = args.iter().map(|n| n.parse().unwrap()).collect();
        let mut sum = Digest::new();
        let mut all = |values: &[f64]| values.iter().for_each(|&x| sum.add(x));
        match (cells[0], &args[..]) {
            ("healing", &[world, condition, seed]) => all(&protocol::healing_run(
                world as u32,
                condition as u32,
                seed as f64,
            )),
            ("modules", &[condition, seed]) => {
                all(&protocol::modules_run(condition as u32, seed as f64))
            }
            ("lives", &[seed]) => all(protocol::lives_run(seed as f64).as_flattened()),
            ("twin", &[seed, healing, hurt]) => {
                let modules = protocol::healing_modules(healing as u32);
                all(protocol::trauma_trace(seed as f64, modules, hurt == 1).as_flattened())
            }
            ("field", &[seed, souls, seconds, legacy]) => {
                field(seed, souls as usize, seconds as u32, legacy, &mut sum)
            }
            _ => panic!("{cells:?}"),
        }
        assert_eq!(sum.value(), hex(expected), "{cells:?}");
    }
}
