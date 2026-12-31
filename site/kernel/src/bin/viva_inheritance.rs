//! The inheritance experiment on every core, for `gleam run -- inheritance
//! --engine=native`. Gleam starts this program, checks what it prints and
//! writes the CSV itself.
//!
//!     viva_inheritance 1 <first seed> <seeds> <seconds>
//!     seed,world,arm,metric,<64 bits of the value, in hexadecimal>
//!     end <rows>

use std::io::{self, BufWriter, Write};
use std::process::ExitCode;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use viva_kernel::inheritance::{self, Run};
use viva_kernel::trace::Trace;

/// Changes with the format of the output.
const PROTOCOL: u32 = 1;

/// `seed * 1000 + ...` must stay an exact double.
const LAST_SEED: u64 = 1 << 42;

const USAGE: &str =
    "usage: viva_inheritance --first-seed=N --seeds=N --seconds=N [--threads=N] [--trace]
  --trace prints the state at every turning point instead of the metrics";

struct Options {
    first: u64,
    seeds: u64,
    seconds: u64,
    threads: usize,
    trace: bool,
}

fn options(args: impl Iterator<Item = String>) -> Result<Options, String> {
    let [mut first, mut seeds, mut seconds, mut threads] = [None; 4];
    let mut trace = false;
    for arg in args {
        if arg == "--trace" {
            trace = true;
            continue;
        }
        let (name, value) = arg.split_once('=').ok_or(format!("unknown flag {arg}"))?;
        let slot = match name {
            "--first-seed" => &mut first,
            "--seeds" => &mut seeds,
            "--seconds" => &mut seconds,
            "--threads" => &mut threads,
            _ => return Err(format!("unknown flag {name}")),
        };
        let value = value.parse::<u64>();
        *slot = Some(value.map_err(|_| format!("{name} needs a whole number"))?);
    }
    let options = Options {
        first: first.ok_or("--first-seed is missing")?,
        seeds: seeds.ok_or("--seeds is missing")?,
        seconds: seconds.ok_or("--seconds is missing")?,
        threads: match threads {
            Some(n) => n as usize,
            None => thread::available_parallelism().map_or(1, |n| n.get()),
        },
        trace,
    };
    let last = options.first.checked_add(options.seeds);
    if last.is_none_or(|last| last > LAST_SEED) {
        return Err(format!("seeds must stay below {LAST_SEED}"));
    }
    // A day of simulated time: far below any overflow of the counters.
    if options.seeds == 0 || options.threads == 0 || !(1..=86_400).contains(&options.seconds) {
        return Err("expected 1 or more seeds and threads, and 1 to 86400 seconds".into());
    }
    Ok(options)
}

/// Every seed on its own, in any order, and the results in the order of the seeds.
fn run(o: &Options) -> Vec<[Run; 10]> {
    let results: Vec<OnceLock<[Run; 10]>> = (0..o.seeds).map(|_| OnceLock::new()).collect();
    let next = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..o.threads.min(results.len()) {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(slot) = results.get(i) else { break };
                    let seed = (o.first + i as u64) as f64;
                    let _ = slot.set(inheritance::run(seed, o.seconds as usize, &mut ()));
                }
            });
        }
    });
    results.into_iter().flat_map(OnceLock::into_inner).collect()
}

fn print(o: &Options, results: &[[Run; 10]]) -> io::Result<()> {
    let mut out = BufWriter::new(io::stdout().lock());
    let Options {
        first,
        seeds,
        seconds,
        ..
    } = o;
    writeln!(out, "viva_inheritance {PROTOCOL} {first} {seeds} {seconds}")?;
    let mut rows = 0;
    for (seed, runs) in (*first..).zip(results) {
        for run in runs {
            let world = if run.swapped { "swapped" } else { "same" };
            let arm = run.arm.name();
            for (metric, value) in run.metrics() {
                writeln!(
                    out,
                    "{seed},{world},{arm},{metric},{:016x}",
                    value.to_bits()
                )?;
                rows += 1;
            }
        }
    }
    writeln!(out, "end {rows}")?;
    out.flush()
}

fn trace(o: &Options) -> io::Result<()> {
    let mut out = io::stdout().lock();
    for seed in o.first..o.first + o.seeds {
        let mut trace = Trace::default();
        inheritance::run(seed as f64, o.seconds as usize, &mut trace);
        writeln!(out, "seed {seed} {}", o.seconds)?;
        out.write_all(trace.text.as_bytes())?;
    }
    out.flush()
}

fn main() -> ExitCode {
    let options = match options(std::env::args().skip(1)) {
        Ok(options) => options,
        Err(why) => {
            eprintln!("viva_inheritance: {why}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let printed = if options.trace {
        trace(&options)
    } else {
        print(&options, &run(&options))
    };
    match printed {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("viva_inheritance: {why}");
            ExitCode::FAILURE
        }
    }
}
