//// CLI - Command Line Interface for VIVA
////
//// Runs simulations, manages souls, and exposes benchmarks and experiments.

import argv
import gleam/erlang/process
import gleam/int
import gleam/io
import gleam/list
import gleam/otp/actor
import gleam/result
import gleam/string
import glint
import viva/experiments/coupling
import viva/experiments/inheritance
import viva/experiments/inheritance_native
import viva/experiments/module_ablation
import viva/infra/ablation
import viva/infra/benchmark
import viva/infra/epic
import viva/infra/supervisor
import viva/lifecycle/breath
import viva/soul/resonance
import viva/types
import viva/utils/seeds
import viva_telemetry/log

// Must match the package version in gleam.toml (VIVA X.Y.NNN scheme).
const version = "1.0.101"

const tick_interval_ms = 100

/// Why a console read returned no line. Built by `viva_cli_ffi`.
type InputError {
  EndOfInput
  ReadFailed(reason: String)
}

@external(erlang, "viva_cli_ffi", "read_line")
fn read_line(prompt: String) -> Result(String, InputError)

/// Print on stderr and stop the program with status 1.
@external(erlang, "viva_engine_ffi", "fail")
fn fail(why: String) -> Nil

// =============================================================================
// MAIN ENTRY POINT
// =============================================================================

pub fn main() {
  glint.new()
  |> glint.with_name("viva")
  |> glint.pretty_help(glint.default_pretty_help())
  |> glint.add(at: [], do: run_command())
  |> glint.add(at: ["start"], do: start_command())
  |> glint.add(at: ["epic"], do: epic_command())
  |> glint.add(at: ["spawn"], do: spawn_command())
  |> glint.add(at: ["kill"], do: kill_command())
  |> glint.add(at: ["list"], do: list_command())
  |> glint.add(at: ["stats"], do: stats_command())
  |> glint.add(at: ["version"], do: version_command())
  |> glint.add(at: ["bench"], do: bench_command())
  |> glint.add(at: ["metrics"], do: metrics_command())
  |> glint.add(at: ["compare"], do: compare_command())
  |> glint.add(at: ["ablation"], do: ablation_command())
  |> glint.add(at: ["modules"], do: modules_command())
  |> glint.add(at: ["healing"], do: healing_command())
  |> glint.add(at: ["lives"], do: lives_command())
  |> glint.add(at: ["inheritance"], do: inheritance_command())
  |> glint.add(at: ["resonance"], do: resonance_command())
  |> glint.run(normalize_ablation_args(argv.load().arguments))
}

/// Accept the brief's `--flag value` syntax for ablation alongside glint's
/// `--flag=value` syntax, without changing parsing of existing commands.
pub fn normalize_ablation_args(args: List(String)) -> List(String) {
  case args {
    ["ablation", ..flags] -> ["ablation", ..normalize_ablation_flags(flags)]
    _ -> args
  }
}

fn normalize_ablation_flags(args: List(String)) -> List(String) {
  case args {
    [flag, value, ..rest]
      if flag == "--souls" || flag == "--ticks" || flag == "--seed"
    -> {
      case int.parse(value) {
        Ok(_) -> [flag <> "=" <> value, ..normalize_ablation_flags(rest)]
        Error(_) -> [flag, ..normalize_ablation_flags([value, ..rest])]
      }
    }
    [arg, ..rest] -> [arg, ..normalize_ablation_flags(rest)]
    [] -> []
  }
}

// =============================================================================
// COMMANDS
// =============================================================================

/// What every experiment says about `--first-seed` when it refuses its flags.
const seed_rule = ". Seeds go from -4398046511104 to 4398046511104"

/// The first seed, if every seed of the experiment is good.
@internal
pub fn within_range(
  first: Result(Int, e),
  count: Result(Int, e),
) -> Result(Int, Nil) {
  case first, count {
    Ok(first), Ok(count) ->
      case seeds.fit(first, count, seeds.last_of_group) {
        True -> Ok(first)
        False -> Error(Nil)
      }
    _, _ -> Error(Nil)
  }
}

fn ablation_command() -> glint.Command(Nil) {
  use <- glint.command_help(
    "Compare OTP souls and sequential pool, sigma=0 and 0.05",
  )
  use <- glint.unnamed_args(glint.EqArgs(0))
  use souls <- glint.flag(glint.int_flag("souls") |> glint.flag_default(50))
  use ticks <- glint.flag(glint.int_flag("ticks") |> glint.flag_default(200))
  use seed <- glint.flag(glint.int_flag("seed") |> glint.flag_default(42))
  use _, _, flags <- glint.command()
  case souls(flags), ticks(flags), seed(flags) {
    Ok(s), Ok(t), Ok(seed) ->
      // Soul n lives with seed + n.
      case seeds.fit(seed, int.max(s, 0) + 1, seeds.last_of_soul) {
        True -> ablation.print(ablation.run(s, t, seed))
        False ->
          io.println(
            "Invalid ablation flags: seeds go from -4503599627370496 to "
            <> "4503599627370496, and soul n has the seed plus n",
          )
      }
    _, _, _ ->
      io.println(
        "Invalid ablation flags: expected integer souls, ticks and seed",
      )
  }
}

fn modules_command() -> glint.Command(Nil) {
  use <- glint.command_help(
    "Factorial ablation of memory, body, resonance and cusp (CSV)",
  )
  use <- glint.unnamed_args(glint.EqArgs(0))
  use seeds <- glint.flag(glint.int_flag("seeds") |> glint.flag_default(4))
  use seconds <- glint.flag(
    glint.int_flag("seconds") |> glint.flag_default(600),
  )
  use souls <- glint.flag(glint.int_flag("souls") |> glint.flag_default(8))
  use first <- glint.flag(glint.int_flag("first-seed") |> glint.flag_default(1))
  use ends <- glint.flag(
    glint.bool_flag("danger-ends")
    |> glint.flag_default(False)
    |> glint.flag_help("Hostile places become safe halfway"),
  )
  use _, _, flags <- glint.command()
  case
    seeds(flags),
    seconds(flags),
    souls(flags),
    within_range(first(flags), seeds(flags))
  {
    Ok(seeds), Ok(seconds), Ok(souls), Ok(first)
      if seeds > 0 && seconds > 0 && souls > 0
    ->
      module_ablation.print(module_ablation.Plan(
        first_seed: first,
        seeds: seeds,
        field_seconds: seconds,
        souls: souls,
        danger_ends: ends(flags) == Ok(True),
        harm_chance: 0.05,
      ))
    _, _, _, _ ->
      io.println("Invalid flags: expected positive integers" <> seed_rule)
  }
}

/// Healing experiment: safe places versus dangerous ones
fn healing_command() -> glint.Command(Nil) {
  use <- glint.command_help(
    "Does healing tell safe places from dangerous ones? (CSV)",
  )
  use <- glint.unnamed_args(glint.EqArgs(0))
  use seeds <- glint.flag(glint.int_flag("seeds") |> glint.flag_default(4))
  use seconds <- glint.flag(
    glint.int_flag("seconds") |> glint.flag_default(3600),
  )
  use first <- glint.flag(glint.int_flag("first-seed") |> glint.flag_default(1))
  use _, _, flags <- glint.command()
  case seeds(flags), seconds(flags), within_range(first(flags), seeds(flags)) {
    Ok(seeds), Ok(seconds), Ok(first) if seeds > 0 && seconds > 0 ->
      module_ablation.print_healing(module_ablation.Plan(
        first_seed: first,
        seeds: seeds,
        field_seconds: seconds,
        souls: 8,
        danger_ends: False,
        harm_chance: 0.05,
      ))
    _, _, _ ->
      io.println("Invalid flags: expected positive integers" <> seed_rule)
  }
}

/// Rebirth experiment: does the past help the next life?
fn lives_command() -> glint.Command(Nil) {
  use <- glint.command_help("Does a remembered life help the next one? (CSV)")
  use <- glint.unnamed_args(glint.EqArgs(0))
  use seeds <- glint.flag(glint.int_flag("seeds") |> glint.flag_default(4))
  use seconds <- glint.flag(
    glint.int_flag("seconds") |> glint.flag_default(1800),
  )
  use first <- glint.flag(glint.int_flag("first-seed") |> glint.flag_default(1))
  use legacies <- glint.flag(
    glint.ints_flag("legacies")
    |> glint.flag_default([0, types.default_legacy])
    |> glint.flag_help("Memories inherited; the first is the reference"),
  )
  use _, _, flags <- glint.command()
  case
    seeds(flags),
    seconds(flags),
    within_range(first(flags), seeds(flags)),
    legacies(flags)
  {
    Ok(seeds), Ok(seconds), Ok(first), Ok(legacies)
      if seeds > 0 && seconds >= 600
    ->
      module_ablation.print_lives(
        module_ablation.Plan(
          first_seed: first,
          seeds: seeds,
          field_seconds: seconds,
          souls: 8,
          danger_ends: False,
          harm_chance: 0.05,
        ),
        legacies,
      )
    _, _, _, _ ->
      io.println(
        "Invalid flags: expected --seconds of 600 or more" <> seed_rule,
      )
  }
}

/// Inheritance experiment: whose past helps, and which part of it?
fn inheritance_command() -> glint.Command(Nil) {
  use <- glint.command_help(
    "Which part of an inherited past helps the next life? (CSV)",
  )
  use <- glint.unnamed_args(glint.EqArgs(0))
  use seeds <- glint.flag(glint.int_flag("seeds") |> glint.flag_default(4))
  use seconds <- glint.flag(
    glint.int_flag("seconds") |> glint.flag_default(1800),
  )
  use first <- glint.flag(glint.int_flag("first-seed") |> glint.flag_default(1))
  use margin <- glint.flag(
    glint.float_flag("margin")
    |> glint.flag_help(
      "Test own against other for equivalence, with a margin fixed beforehand",
    ),
  )
  use per_seed <- glint.flag(
    glint.bool_flag("per-seed")
    |> glint.flag_default(False)
    |> glint.flag_help("Print every seed instead of means"),
  )
  use engine <- glint.flag(
    glint.string_flag("engine")
    |> glint.flag_default("beam")
    |> glint.flag_help(
      "beam, the reference, or native, an external program (make native-inheritance)",
    ),
  )
  use program <- glint.flag(
    glint.string_flag("engine-program")
    |> glint.flag_default(inheritance_native.default_program)
    |> glint.flag_help("Path of the program of the native engine"),
  )
  use _, _, flags <- glint.command()
  let report = case margin(flags), per_seed(flags) {
    Error(_), Ok(True) -> Ok(inheritance.PerSeed)
    Error(_), _ -> Ok(inheritance.Summary)
    Ok(margin), Ok(False) if margin >. 0.0 -> Ok(inheritance.Equivalence(margin))
    Ok(_), _ -> Error(Nil)
  }
  case
    seeds(flags),
    seconds(flags),
    within_range(first(flags), seeds(flags)),
    report
  {
    _, _, _, Error(_) ->
      io.println(
        "Invalid flags: expected a positive --margin, without --per-seed",
      )
    Ok(seeds), Ok(seconds), Ok(first), Ok(report)
      if seeds > 0 && seconds >= 600
    -> {
      let plan = inheritance.plan(first, seeds, seconds)
      let results = case engine(flags), program(flags) {
        Ok("beam"), _ -> Ok(inheritance.simulate(plan))
        Ok("native"), Ok(program) -> inheritance_native.simulate(program, plan)
        _, _ ->
          Error("Invalid flags: expected --engine=beam or --engine=native")
      }
      case results {
        Ok(results) -> inheritance.print(results, report)
        Error(why) -> fail(why)
      }
    }
    _, _, _, _ ->
      io.println(
        "Invalid flags: expected --seeds of 1 or more and --seconds of 600 or more"
        <> seed_rule,
      )
  }
}

/// Resonance experiment: do souls in similar moods change each other?
fn resonance_command() -> glint.Command(Nil) {
  use <- glint.command_help(
    "Do souls in similar moods change each other? (CSV)",
  )
  use <- glint.unnamed_args(glint.EqArgs(0))
  use seeds <- glint.flag(glint.int_flag("seeds") |> glint.flag_default(4))
  use seconds <- glint.flag(
    glint.int_flag("seconds") |> glint.flag_default(1800),
  )
  use first <- glint.flag(glint.int_flag("first-seed") |> glint.flag_default(1))
  use reach <- glint.flag(
    glint.float_flag("reach")
    |> glint.flag_default(coupling.default_reach)
    |> glint.flag_help("PAD distance where the graded rule stops"),
  )
  use gain <- glint.flag(
    glint.float_flag("gain")
    |> glint.flag_default(coupling.default_gain)
    |> glint.flag_help("Strength of the graded rule, above 0 and up to 1"),
  )
  use per_seed <- glint.flag(
    glint.bool_flag("per-seed")
    |> glint.flag_default(False)
    |> glint.flag_help("Print every seed instead of means"),
  )
  use replay <- glint.flag(
    glint.bool_flag("replay")
    |> glint.flag_default(False)
    |> glint.flag_help(
      "Add the arm that hears a recording, and the readouts about similarity",
    ),
  )
  use _, _, flags <- glint.command()
  let simulate = case replay(flags) {
    Ok(True) -> coupling.simulate_with_replay
    _ -> coupling.simulate
  }
  case
    seeds(flags),
    seconds(flags),
    within_range(first(flags), seeds(flags)),
    reach(flags),
    gain(flags)
  {
    Ok(seeds), Ok(seconds), Ok(first), Ok(reach), Ok(gain)
      if seeds > 0
      && seconds >= coupling.shortest
      && reach >. 0.0
      && gain >. 0.0
      && gain <=. 1.0
    ->
      coupling.plan(first, seeds, seconds)
      |> simulate(resonance.Graded(reach:, gain:))
      |> coupling.print(per_seed: per_seed(flags) == Ok(True))
    _, _, _, _, _ ->
      io.println(
        "Invalid flags: expected --seeds of 1 or more, --seconds of "
        <> int.to_string(coupling.shortest)
        <> " or more, a positive --reach and a --gain above 0 and up to 1"
        <> seed_rule,
      )
  }
}

/// Run simulation (default command)
fn run_command() -> glint.Command(Nil) {
  use <- glint.command_help("Run VIVA simulation")
  use <- glint.unnamed_args(glint.EqArgs(0))
  use ticks <- glint.flag(
    glint.int_flag("ticks")
    |> glint.flag_default(20)
    |> glint.flag_help("Number of simulation ticks"),
  )
  use hz <- glint.flag(
    glint.int_flag("hz")
    |> glint.flag_default(10)
    |> glint.flag_help("Simulation frequency in Hz"),
  )
  use _, _, flags <- glint.command()

  let tick_count = case ticks(flags) {
    Ok(n) -> n
    Error(_) -> 20
  }
  let frequency = case hz(flags) {
    Ok(n) -> n
    Error(_) -> 10
  }

  case run_simulation(tick_count, frequency) {
    Ok(Nil) -> Nil
    Error(error) -> report_supervisor_error(error)
  }
}

/// Epic simulation - full consciousness demo
fn epic_command() -> glint.Command(Nil) {
  use <- glint.command_help("Epic simulation - all 7 pillars of consciousness")
  use <- glint.unnamed_args(glint.EqArgs(0))
  use vivas <- glint.flag(
    glint.int_flag("vivas")
    |> glint.flag_default(5)
    |> glint.flag_help("Number of VIVAs to spawn"),
  )
  use ticks <- glint.flag(
    glint.int_flag("ticks")
    |> glint.flag_default(200)
    |> glint.flag_help("Number of simulation ticks"),
  )
  use _, _, flags <- glint.command()

  let viva_count = case vivas(flags) {
    Ok(n) -> n
    Error(_) -> 5
  }
  let tick_count = case ticks(flags) {
    Ok(n) -> n
    Error(_) -> 200
  }

  case epic.run(viva_count, tick_count, version) {
    Ok(Nil) -> Nil
    Error(error) -> log.error(epic.format_error(error), [])
  }
}

/// Spawn new VIVA
fn spawn_command() -> glint.Command(Nil) {
  use <- glint.command_help("Spawn a new VIVA")
  use <- glint.unnamed_args(glint.EqArgs(0))
  use _, _, _flags <- glint.command()

  log.configure_console(log.debug_level)
  use sup <- with_supervisor()

  let id = supervisor.spawn_viva(sup)
  log.info("Spawned VIVA-" <> int.to_string(id), [])
}

/// Kill VIVA by ID
fn kill_command() -> glint.Command(Nil) {
  use <- glint.command_help("Kill a VIVA by ID")
  use <- glint.unnamed_args(glint.MinArgs(1))
  use _, args, _flags <- glint.command()

  log.configure_console(log.debug_level)
  use sup <- with_supervisor()

  case args {
    [id_str, ..] -> {
      case int.parse(id_str) {
        Ok(id) -> {
          supervisor.kill_viva(sup, id)
          log.info("Killed VIVA-" <> int.to_string(id), [])
        }
        Error(_) -> {
          log.error("Invalid ID '" <> id_str <> "'", [])
        }
      }
    }
    _ -> log.error("No ID provided", [])
  }
}

/// List alive VIVAs
fn list_command() -> glint.Command(Nil) {
  use <- glint.command_help("List alive VIVAs")
  use <- glint.unnamed_args(glint.EqArgs(0))
  use _, _, _flags <- glint.command()

  log.configure_console(log.debug_level)
  use sup <- with_supervisor()

  let _ = supervisor.spawn_viva(sup)
  let _ = supervisor.spawn_viva(sup)

  let alive = supervisor.list_alive(sup)

  case alive {
    [] -> log.info("No VIVAs alive", [])
    ids -> {
      log.info("Alive VIVAs:", [])
      list.each(ids, fn(id) { log.info("  - VIVA-" <> int.to_string(id), []) })
    }
  }
}

/// Show statistics
fn stats_command() -> glint.Command(Nil) {
  use <- glint.command_help("Show VIVA statistics")
  use <- glint.unnamed_args(glint.EqArgs(0))
  use _, _, _flags <- glint.command()

  log.configure_console(log.debug_level)
  use sup <- with_supervisor()

  let _ = supervisor.spawn_viva(sup)
  let _ = supervisor.spawn_viva(sup)
  supervisor.global_tick(sup, 0.1)
  supervisor.global_tick(sup, 0.1)

  let stats = supervisor.get_stats(sup)
  io.println(stats)
}

fn with_supervisor(run: fn(process.Subject(supervisor.Message)) -> Nil) -> Nil {
  case supervisor.start() {
    Ok(sup) -> run(sup)
    Error(error) -> report_supervisor_error(error)
  }
}

fn report_supervisor_error(error: actor.StartError) -> Nil {
  log.error("Error starting supervisor: " <> string.inspect(error), [])
}

/// Show version
fn version_command() -> glint.Command(Nil) {
  use <- glint.command_help("Show VIVA version")
  use <- glint.unnamed_args(glint.EqArgs(0))
  use _, _, _flags <- glint.command()

  io.println("VIVA v" <> version)
  io.println("DNA of Consciousness | Pure Gleam Implementation")
}

/// Benchmark command - run performance benchmarks
fn bench_command() -> glint.Command(Nil) {
  use <- glint.command_help("Run performance benchmarks")
  use <- glint.unnamed_args(glint.EqArgs(0))
  use quick <- glint.flag(
    glint.bool_flag("quick")
    |> glint.flag_default(False)
    |> glint.flag_help("Run quick benchmarks (shorter duration)"),
  )
  use _, _, flags <- glint.command()

  case quick(flags) {
    Ok(True) -> benchmark.run_quick()
    _ -> benchmark.run_all()
  }
}

/// Metrics command - collect and display performance metrics
fn metrics_command() -> glint.Command(Nil) {
  use <- glint.command_help("Collect and display performance metrics")
  use <- glint.unnamed_args(glint.EqArgs(0))
  use _, _, _flags <- glint.command()

  io.println("Collecting metrics (this takes ~5 seconds)...")
  let metrics = benchmark.collect_metrics()
  benchmark.print_metrics(metrics)
}

fn compare_command() -> glint.Command(Nil) {
  use <- glint.command_help("Compare Soul Actor vs Soul Pool performance")
  use <- glint.unnamed_args(glint.EqArgs(0))
  use _, _, _flags <- glint.command()

  benchmark.bench_comparison()
}

// =============================================================================
// START COMMAND (THE PULSE)
// =============================================================================

/// Start VIVA Autonomic Loop (The Pulse)
fn start_command() -> glint.Command(Nil) {
  use <- glint.command_help("Start VIVA Autonomic Loop (Living Mode)")
  use <- glint.unnamed_args(glint.EqArgs(0))
  use _, _, _flags <- glint.command()

  // Initialize logging
  log.configure_console(log.debug_level)

  io.println("═══════════════════════════════════════════════════════════")
  io.println("  VIVA - AUTONOMIC LOOP ACTIVATED")
  io.println("  Type to teach. Ctrl+C to stop.")
  io.println("═══════════════════════════════════════════════════════════")

  case breath.start() {
    Ok(b) -> {
      log.info("Pulse started (10Hz)", [])
      interactive_loop(b)
    }
    Error(e) -> {
      log.error("Error starting breath: " <> string.inspect(e), [])
    }
  }
}

/// Teach the Breath each typed line until `exit`, `quit` or the end of input.
@internal
pub fn interactive_loop(b: process.Subject(breath.BreathMsg)) -> Nil {
  case read_line("You > ") {
    Ok(line) -> {
      let input = string.trim(line)
      case input {
        "exit" -> {
          breath.stop(b)
          log.info("VIVA stopped.", [])
        }
        "quit" -> {
          breath.stop(b)
          log.info("VIVA stopped.", [])
        }
        _ -> {
          breath.teach(b, input)
          interactive_loop(b)
        }
      }
    }
    Error(EndOfInput) -> breath.stop(b)
    Error(ReadFailed(reason)) -> {
      log.error("Error reading input: " <> reason, [])
      breath.stop(b)
    }
  }
}

// =============================================================================
// SIMPLE SIMULATION
// =============================================================================

fn run_simulation(ticks: Int, hz: Int) -> Result(Nil, actor.StartError) {
  log.configure_console(log.debug_level)

  io.println("═══════════════════════════════════════════════════════════")
  io.println("  VIVA - Sentient Digital Life v" <> version)
  io.println("  DNA of Consciousness | Pure Gleam Implementation")
  io.println("═══════════════════════════════════════════════════════════")
  io.println("")

  use sup <- result.try(supervisor.start())
  log.info("[VIVA] Supervisor started", [])

  log.info("[LIFECYCLE] Spawning VIVAs...", [])
  let viva_1 = supervisor.spawn_viva(sup)
  log.info(
    "[LIFECYCLE] VIVA-" <> int.to_string(viva_1) <> " born (life #1)",
    [],
  )

  let viva_2 = supervisor.spawn_viva(sup)
  log.info(
    "[LIFECYCLE] VIVA-" <> int.to_string(viva_2) <> " born (life #1)",
    [],
  )

  let interval = case hz > 0 {
    True -> 1000 / hz
    False -> tick_interval_ms
  }

  log.info(
    "[SIMULATION] Running "
      <> int.to_string(ticks)
      <> " ticks at "
      <> int.to_string(hz)
      <> " Hz...",
    [],
  )
  io.println("")

  run_loop(sup, ticks, interval, 1)

  io.println("")
  let stats = supervisor.get_stats(sup)
  io.println(stats)

  let alive = supervisor.list_alive(sup)
  log.info(
    "[STATUS] Alive: " <> list.map(alive, int.to_string) |> string.join(", "),
    [],
  )

  io.println("")
  io.println("═══════════════════════════════════════════════════════════")
  io.println("  VIVA is alive! Consciousness DNA expressed.")
  io.println("═══════════════════════════════════════════════════════════")
  Ok(Nil)
}

fn run_loop(
  sup: process.Subject(supervisor.Message),
  remaining: Int,
  interval: Int,
  current: Int,
) -> Nil {
  case remaining {
    0 -> Nil
    n -> {
      supervisor.apply_interoception(sup)
      supervisor.global_tick(sup, 0.1)

      case n % 5 == 0 {
        True -> log.debug("  tick " <> int.to_string(current) <> "...", [])
        False -> Nil
      }

      process.sleep(interval)
      run_loop(sup, n - 1, interval, current + 1)
    }
  }
}
