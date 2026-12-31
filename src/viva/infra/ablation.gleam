//// Reproducible actors-versus-sequential ablation, with shared soul dynamics.
//// Both paths use dt=0.1, identical seeded stimuli and resonance event order.
//// Telemetry/hardware sampling is off. Stop at lifecycle transitions: the
//// sequential pool has no Creator/rebirth pipeline, so comparing past a death
//// would change a second variable. Such a run is explicitly INCOMPLETE.
//// Its last tick/final states include the transition and are incomparable;
//// max_abs_diff in that report is diagnostic, not an actors-only comparison.

import gleam/dict.{type Dict}
import gleam/erlang/process.{type Subject}
import gleam/float
import gleam/int
import gleam/io
import gleam/list
import gleam/option.{type Option, None, Some}
import viva/infra/supervisor
import viva/soul/resonance
import viva/soul/soul
import viva/soul/soul_pool
import viva/types.{type VivaSnapshot}
import viva_emotion/pad.{type Pad}
import viva_emotion/stimulus.{type Stimulus}
import viva_math/random

/// Outputs for a single diffusion amplitude. Means exclude the initial state.
pub type CaseReport {
  CaseReport(
    noise_sigma: Float,
    mean_actor: List(Pad),
    mean_sequential: List(Pad),
    final_actor: List(#(Int, Pad)),
    final_sequential: List(#(Int, Pad)),
    /// Maximum difference across every axis, soul and observed tick.
    max_abs_diff: Float,
    verdict: String,
    resonance_events: Int,
    error: Option(String),
  )
}

/// Both deterministic and noisy comparisons for one requested experiment.
pub type AblationReport {
  AblationReport(souls: Int, ticks: Int, seed: Int, cases: List(CaseReport))
}

/// Compare real supervisor/actors with complete souls in a sequential pool.
/// Negative sizes are treated as zero. Each soul owns seed + its numeric ID;
/// the stimulus schedule uses a separate stream initialized from seed.
pub fn run(souls: Int, ticks: Int, seed: Int) -> AblationReport {
  let souls = int.max(0, souls)
  let ticks = int.max(0, ticks)
  AblationReport(
    souls,
    ticks,
    seed,
    list.map([0.0, 0.05], fn(sigma) { run_case(souls, ticks, seed, sigma) }),
  )
}

fn run_case(count: Int, ticks: Int, seed: Int, sigma: Float) -> CaseReport {
  let states =
    list.index_map(list.repeat(Nil, count), fn(_, index) {
      let id = index + 1
      let config =
        types.VivaConfig(
          ..types.default_config("ablation-" <> int.to_string(id)),
          noise_sigma: sigma,
          seed: seed + id,
        )
      soul.init(id, config)
    })
  let report = CaseReport(sigma, [], [], [], [], 0.0, "IDENTICAL", 0, None)
  case start_actors(states, dict.new()) {
    Error(message) ->
      CaseReport(..report, verdict: "ERROR", error: Some(message))
    Ok(actors) ->
      case supervisor.start_with_souls(actors) {
        Error(_) -> {
          stop_actors(actors)
          CaseReport(
            ..report,
            verdict: "ERROR",
            error: Some("Supervisor failed to start"),
          )
        }
        Ok(sup) -> {
          let result =
            compare_ticks(
              sup,
              soul_pool.sequential(states),
              actors,
              ticks,
              0,
              random.from_int(seed),
              report,
            )
          process.send(sup, supervisor.Stop)
          result
        }
      }
  }
}

fn start_actors(
  states: List(soul.SoulState),
  actors: Dict(Int, Subject(soul.Message)),
) -> Result(Dict(Int, Subject(soul.Message)), String) {
  case states {
    [] -> Ok(actors)
    [state, ..rest] ->
      case soul.start_from_state(state) {
        Ok(subject) ->
          start_actors(rest, dict.insert(actors, state.id, subject))
        Error(_) -> {
          stop_actors(actors)
          Error("Soul actor failed to start")
        }
      }
  }
}

fn stop_actors(actors: Dict(Int, Subject(soul.Message))) {
  dict.each(actors, fn(_, subject) { process.send(subject, soul.Stop) })
}

fn compare_ticks(
  sup: Subject(supervisor.Message),
  pool: soul_pool.SequentialPool,
  actors: Dict(Int, Subject(soul.Message)),
  remaining: Int,
  tick: Int,
  seed: random.Seed,
  report: CaseReport,
) -> CaseReport {
  case remaining <= 0 {
    True -> finish(report, actor_snapshots(actors), pool_snapshots(pool))
    False -> {
      let #(pool, seed) = apply_schedule(pool, actors, tick, seed)
      // The sender of stimuli differs from the sender of supervisor ticks.
      // Request/reply barriers ensure stimuli arrive before either path ticks.
      let _ = actor_snapshots(actors)
      supervisor.global_tick(sup, 0.1)
      let sup_state = supervisor.get_state(sup)
      let pool = soul_pool.sequential_tick(pool, 0.1)
      let #(_, events) =
        supervisor.propagate_snapshots(pool_snapshots(pool), tick)
      let pool =
        list.fold(events, pool, fn(pool, event) {
          case dict.get(pool, event.target) {
            Error(_) -> pool
            Ok(target) -> {
              let old = target.emotional.pad
              let next = resonance.apply_resonance(old, event, 0.5)
              soul_pool.sequential_input(
                pool,
                event.target,
                soul.Delta(
                  next.pleasure -. old.pleasure,
                  next.arousal -. old.arousal,
                  next.dominance -. old.dominance,
                ),
              )
            }
          }
        })
      // A liberated actor has stopped. Compare only surviving ids, never
      // zip the shorter snapshot list with the original sequential pool.
      let a = actor_snapshots(sup_state.souls)
      let pool = case dict.size(sup_state.souls) == dict.size(pool) {
        True -> pool
        False ->
          dict.filter(pool, fn(id, _) { dict.has_key(sup_state.souls, id) })
      }
      let b = pool_snapshots(pool)
      let report =
        CaseReport(
          ..report,
          mean_actor: [mean_pad(a), ..report.mean_actor],
          mean_sequential: [mean_pad(b), ..report.mean_sequential],
          max_abs_diff: float.max(report.max_abs_diff, max_diff(a, b)),
          resonance_events: report.resonance_events + list.length(events),
        )
      case list.is_empty(sup_state.events) {
        False ->
          finish(
            CaseReport(
              ..report,
              error: Some(
                "Lifecycle on last reported tick: final states incomparable; sequential pool has no rebirth; comparison stopped",
              ),
            ),
            a,
            b,
          )
        True ->
          compare_ticks(
            sup,
            pool,
            actors,
            remaining - 1,
            tick + 1,
            seed,
            report,
          )
      }
    }
  }
}

fn apply_schedule(
  pool: soul_pool.SequentialPool,
  actors: Dict(Int, Subject(soul.Message)),
  tick: Int,
  seed: random.Seed,
) -> #(soul_pool.SequentialPool, random.Seed) {
  case tick % 10 == 0 {
    False -> #(pool, seed)
    True ->
      list.fold(dict.to_list(actors), #(pool, seed), fn(acc, pair) {
        let #(id, subject) = pair
        let #(u, seed) = random.uniform(acc.1)
        let stimulus: Stimulus = case u <. 0.5 {
          True -> stimulus.Acceptance
          False -> stimulus.Threat
        }
        let intensity = 0.02 +. u *. 0.08
        soul.feel(subject, stimulus, intensity)
        #(
          soul_pool.sequential_input(
            acc.0,
            id,
            soul.Stimulate(stimulus, intensity),
          ),
          seed,
        )
      })
  }
}

fn actor_snapshots(
  actors: Dict(Int, Subject(soul.Message)),
) -> List(VivaSnapshot) {
  list.map(dict.to_list(actors), fn(pair) { soul.get_snapshot(pair.1) })
}

fn pool_snapshots(pool: soul_pool.SequentialPool) -> List(VivaSnapshot) {
  list.map(dict.to_list(pool), fn(pair) {
    let state = pair.1
    types.VivaSnapshot(
      state.id,
      state.emotional.pad,
      state.current_glyph,
      state.alive,
      state.tick_count,
      state.life_number,
      state.age,
    )
  })
}

fn mean_pad(snapshots: List(VivaSnapshot)) -> Pad {
  let sum =
    list.fold(snapshots, pad.neutral(), fn(acc, snapshot) {
      // Use raw construction: pad.add would clamp partial sums and bias means.
      pad.Pad(
        acc.pleasure +. snapshot.pad.pleasure,
        acc.arousal +. snapshot.pad.arousal,
        acc.dominance +. snapshot.pad.dominance,
      )
    })
  let n = int.to_float(int.max(1, list.length(snapshots)))
  pad.Pad(sum.pleasure /. n, sum.arousal /. n, sum.dominance /. n)
}

fn max_diff(a: List(VivaSnapshot), b: List(VivaSnapshot)) -> Float {
  list.fold(list.zip(a, b), 0.0, fn(acc, pair) {
    let a = pair.0.pad
    let b = pair.1.pad
    float.max(
      acc,
      float.max(
        float.absolute_value(a.pleasure -. b.pleasure),
        float.max(
          float.absolute_value(a.arousal -. b.arousal),
          float.absolute_value(a.dominance -. b.dominance),
        ),
      ),
    )
  })
}

fn finish(
  report: CaseReport,
  a: List(VivaSnapshot),
  b: List(VivaSnapshot),
) -> CaseReport {
  let verdict = case report.error {
    Some(_) -> "INCOMPLETE"
    None ->
      case report.max_abs_diff <. 1.0e-9 {
        True -> "IDENTICAL"
        False -> "DIVERGENT"
      }
  }
  CaseReport(
    ..report,
    mean_actor: list.reverse(report.mean_actor),
    mean_sequential: list.reverse(report.mean_sequential),
    final_actor: list.map(a, fn(s) { #(s.id, s.pad) }),
    final_sequential: list.map(b, fn(s) { #(s.id, s.pad) }),
    verdict: verdict,
  )
}

/// Print every tick mean, every final soul and the numerical verdict.
pub fn print(report: AblationReport) {
  io.println(
    "ablation souls="
    <> int.to_string(report.souls)
    <> " ticks="
    <> int.to_string(report.ticks)
    <> " seed="
    <> int.to_string(report.seed)
    <> " dt=0.1 (shared full-soul transitions; no hardware/telemetry)",
  )
  list.each(report.cases, fn(result) {
    io.println("sigma=" <> float.to_string(result.noise_sigma))
    list.index_map(
      list.zip(result.mean_actor, result.mean_sequential),
      fn(pair, i) {
        io.println(
          "tick="
          <> int.to_string(i + 1)
          <> " actor="
          <> pad_text(pair.0)
          <> " sequential="
          <> pad_text(pair.1),
        )
      },
    )
    |> list.each(fn(_) { Nil })
    list.each(list.zip(result.final_actor, result.final_sequential), fn(pair) {
      io.println(
        "soul="
        <> int.to_string(pair.0.0)
        <> " actor="
        <> pad_text(pair.0.1)
        <> " sequential="
        <> pad_text(pair.1.1),
      )
    })
    io.println(
      result.verdict
      <> " max_abs_diff="
      <> float.to_string(result.max_abs_diff)
      <> " resonance_events="
      <> int.to_string(result.resonance_events),
    )
    case result.error {
      None -> Nil
      Some(message) -> io.println("error=" <> message)
    }
  })
}

fn pad_text(p: Pad) -> String {
  "("
  <> float.to_string(p.pleasure)
  <> ","
  <> float.to_string(p.arousal)
  <> ","
  <> float.to_string(p.dominance)
  <> ")"
}
