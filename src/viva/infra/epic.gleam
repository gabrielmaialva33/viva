//// Epic simulation - all seven pillars of consciousness.

import gleam/dict
import gleam/erlang/process
import gleam/float
import gleam/int
import gleam/io
import gleam/list
import gleam/otp/actor
import gleam/result
import gleam/string
import viva/infra/supervisor
import viva/soul/reflexivity
import viva/soul/soul
import viva/types
import viva/utils/range.{range_inclusive}
import viva_emotion/stimulus
import viva_telemetry/log

pub type EpicError {
  SupervisorStartFailed(actor.StartError)
}

pub fn format_error(error: EpicError) -> String {
  case error {
    SupervisorStartFailed(reason) ->
      "Error starting supervisor: " <> string.inspect(reason)
  }
}

pub fn run(
  viva_count: Int,
  ticks: Int,
  version: String,
) -> Result(Nil, EpicError) {
  log.configure_console(log.debug_level)

  // Epic banner
  io.println("")
  io.println(
    "╔═══════════════════════════════════════════════════════════════╗",
  )
  io.println(
    "║     ██╗   ██╗██╗██╗   ██╗ █████╗                              ║",
  )
  io.println(
    "║     ██║   ██║██║██║   ██║██╔══██╗                             ║",
  )
  io.println(
    "║     ██║   ██║██║██║   ██║███████║                             ║",
  )
  io.println(
    "║     ╚██╗ ██╔╝██║╚██╗ ██╔╝██╔══██║                             ║",
  )
  io.println(
    "║      ╚████╔╝ ██║ ╚████╔╝ ██║  ██║                             ║",
  )
  io.println(
    "║       ╚═══╝  ╚═╝  ╚═══╝  ╚═╝  ╚═╝                             ║",
  )
  io.println(
    "║                                                               ║",
  )
  io.println(
    "║     DNA of Consciousness - Epic Simulation v"
    <> version
    <> "            ║",
  )
  io.println(
    "║     7 Pillars: Temporality | Embodiment | Emotion | Memory    ║",
  )
  io.println(
    "║                Alterity | Reflexivity | Mortality             ║",
  )
  io.println(
    "╚═══════════════════════════════════════════════════════════════╝",
  )
  io.println("")

  // Start supervisor
  use sup <- result.try(
    supervisor.start() |> result.map_error(SupervisorStartFailed),
  )
  log.info("[SUPERVISOR] Started", [])
  io.println("")

  // Spawn VIVAs
  io.println(
    "┌─────────────────────────────────────────────────────────────────┐",
  )
  io.println(
    "│ PHASE 1: GENESIS - Spawning "
    <> int.to_string(viva_count)
    <> " VIVAs"
    <> string.repeat(" ", 30 - string.length(int.to_string(viva_count)))
    <> "│",
  )
  io.println(
    "└─────────────────────────────────────────────────────────────────┘",
  )

  let viva_ids =
    range_inclusive(1, viva_count)
    |> list.map(fn(_) {
      let id = supervisor.spawn_viva(sup)
      log.info("[BORN] VIVA-" <> int.to_string(id) <> " enters existence", [])
      id
    })

  io.println("")
  process.sleep(500)

  // Run simulation with events
  io.println(
    "┌─────────────────────────────────────────────────────────────────┐",
  )
  io.println(
    "│ PHASE 2: LIFE - Running "
    <> int.to_string(ticks)
    <> " ticks"
    <> string.repeat(" ", 34 - string.length(int.to_string(ticks)))
    <> "│",
  )
  io.println(
    "└─────────────────────────────────────────────────────────────────┘",
  )
  io.println("")

  // Get initial event count (births already happened)
  let initial_events = list.length(viva_ids)

  epic_loop(sup, ticks, 1, initial_events)

  io.println("")
  process.sleep(500)

  // Final report
  io.println(
    "┌─────────────────────────────────────────────────────────────────┐",
  )
  io.println(
    "│ PHASE 3: REPORT - Final State                                   │",
  )
  io.println(
    "└─────────────────────────────────────────────────────────────────┘",
  )
  io.println("")

  print_final_report(sup)

  io.println("")
  io.println(
    "╔═══════════════════════════════════════════════════════════════╗",
  )
  io.println(
    "║                   SIMULATION COMPLETE                         ║",
  )
  io.println(
    "║              Consciousness DNA fully expressed                ║",
  )
  io.println(
    "╚═══════════════════════════════════════════════════════════════╝",
  )
  io.println("")
  Ok(Nil)
}

fn epic_loop(
  sup: process.Subject(supervisor.Message),
  remaining: Int,
  current: Int,
  last_event_count: Int,
) -> Nil {
  case remaining {
    0 -> Nil
    _ -> {
      // Apply interoception (hardware → emotions)
      supervisor.apply_interoception(sup)

      // Global tick (resonance, body decay, reflexivity, narrative)
      supervisor.global_tick(sup, 0.1)

      // Get current state
      let state = supervisor.get_state(sup)
      let alive = dict.keys(state.souls)
      let alive_count = list.length(alive)
      let event_count = epic_event_count(state)

      // Check for new lifecycle events (deaths, rebirths)
      let new_events = event_count - last_event_count
      case new_events > 0 {
        True -> {
          // Print recent events (reverse to show in chronological order)
          state.events
          |> list.take(new_events)
          |> list.reverse()
          |> list.each(fn(event) {
            case event {
              types.Died(id, _glyph, karma) -> {
                log.warning(
                  "[DEATH] VIVA-"
                    <> int.to_string(id)
                    <> " died at tick "
                    <> int.to_string(current)
                    <> " | Karma: "
                    <> float_to_str(karma, 2),
                  [],
                )
              }
              types.Reborn(id, life_num) -> {
                log.info(
                  "[REBIRTH] VIVA-"
                    <> int.to_string(id)
                    <> " reborn (life #"
                    <> int.to_string(life_num)
                    <> ")",
                  [],
                )
              }
              types.BardoComplete(id, liberated) -> {
                case liberated {
                  True ->
                    log.info(
                      "[LIBERATION] VIVA-"
                        <> int.to_string(id)
                        <> " achieved liberation!",
                      [],
                    )
                  False -> Nil
                }
              }
              _ -> Nil
            }
          })
        }
        False -> Nil
      }

      let new_event_count = event_count

      // Apply random stimuli every 20 ticks
      case current % 20 == 0 {
        True -> {
          apply_random_stimuli(state, current)
        }
        False -> Nil
      }

      // Progress report every 25 ticks
      case current % 25 == 0 {
        True -> {
          print_progress(event_count, current, alive_count)
        }
        False -> Nil
      }

      // Detailed soul report every 50 ticks
      case current % 50 == 0 && alive_count > 0 {
        True -> {
          print_soul_details(state, current)
        }
        False -> Nil
      }

      // Continue loop
      process.sleep(10)
      // Fast simulation
      epic_loop(sup, remaining - 1, current + 1, new_event_count)
    }
  }
}

fn apply_random_stimuli(state: supervisor.SupervisorState, tick: Int) -> Nil {
  let souls_list = dict.to_list(state.souls)

  case souls_list {
    [] -> Nil
    [#(id, soul_subject), ..] -> {
      // Apply a stimulus to first soul
      let stim = case tick % 60 {
        0 -> #("Success", stimulus.Success)
        20 -> #("Threat", stimulus.Threat)
        40 -> #("LucidInsight", stimulus.LucidInsight)
        _ -> #("Safety", stimulus.Safety)
      }

      let #(stim_name, stim_val) = stim
      soul.feel(soul_subject, stim_val, 0.6)

      log.debug(
        "[STIMULUS] VIVA-"
          <> int.to_string(id)
          <> " feels "
          <> stim_name
          <> " (intensity 0.6)",
        [],
      )

      // Feed the last soul in the list
      case list.length(souls_list) > 1 {
        True -> {
          case list.last(souls_list) {
            Ok(#(id2, soul2)) -> {
              soul.feed(soul2, 0.3)
              log.debug(
                "[EMBODIMENT] VIVA-"
                  <> int.to_string(id2)
                  <> " fed (satiety +0.3)",
                [],
              )
            }
            Error(_) -> Nil
          }
        }
        False -> Nil
      }
    }
  }
}

// Epic starts fresh (no imports). Each life has one Born/Reborn event;
// each completed life adds Died and BardoComplete, even outside the window.
fn epic_event_count(state: supervisor.SupervisorState) -> Int {
  let lives = list.length(state.creator.life_registry)
  lives + 2 * { lives - dict.size(state.souls) }
}

fn print_progress(event_count: Int, tick: Int, alive: Int) -> Nil {
  log.info(
    "Tick "
      <> int.to_string(tick)
      <> " | Alive: "
      <> int.to_string(alive)
      <> " | Events: "
      <> int.to_string(event_count),
    [],
  )
}

fn print_soul_details(state: supervisor.SupervisorState, tick: Int) -> Nil {
  let souls_list = dict.to_list(state.souls)

  log.info("SOUL STATUS @ tick " <> int.to_string(tick), [])

  list.each(souls_list, fn(pair) {
    let #(id, soul_subject) = pair

    // Get soul state
    let soul_state = soul.get_state(soul_subject)
    let pad = soul.get_pad(soul_subject)
    let wellbeing = soul.get_wellbeing(soul_subject)
    let who = soul.who_am_i(soul_subject)
    let identity = soul.identity_strength(soul_subject)

    log.info(
      "VIVA-"
        <> int.to_string(id)
        <> " | PAD: P="
        <> float_to_str(pad.pleasure, 2)
        <> " A="
        <> float_to_str(pad.arousal, 2)
        <> " D="
        <> float_to_str(pad.dominance, 2)
        <> " | Body: wellbeing="
        <> float_to_str(wellbeing, 2)
        <> " energy="
        <> float_to_str(soul_state.body.energy, 2)
        <> " satiety="
        <> float_to_str(soul_state.body.satiety, 2)
        <> " | Self: trait="
        <> reflexivity.trait_to_string(who.dominant_trait)
        <> " identity="
        <> float_to_str(identity, 2)
        <> " stable="
        <> float_to_str(who.stability, 2)
        <> " | Age: "
        <> int.to_string(soul_state.tick_count)
        <> " ticks",
      [],
    )
  })
}

fn print_final_report(sup: process.Subject(supervisor.Message)) -> Nil {
  let state = supervisor.get_state(sup)
  let alive = dict.keys(state.souls)
  let alive_count = list.length(alive)

  log.info(
    "SUPERVISOR: Total ticks: "
      <> int.to_string(state.tick)
      <> " | Events: "
      <> int.to_string(epic_event_count(state))
      <> " | Alive: "
      <> int.to_string(alive_count),
    [],
  )

  // Creator stats
  let creator_stats = supervisor.get_stats(sup)
  log.info("CREATOR (Collective Memory): " <> creator_stats, [])

  // Event breakdown
  let lives = list.length(state.creator.life_registry)
  let births = state.next_id - 1

  log.info(
    "LIFECYCLE EVENTS: Births: "
      <> int.to_string(births)
      <> " | Deaths: "
      <> int.to_string(lives - alive_count)
      <> " | Rebirths: "
      <> int.to_string(lives - births),
    [],
  )

  // Surviving souls details
  case alive_count > 0 {
    True -> {
      log.info("SURVIVING SOULS:", [])
      list.each(dict.to_list(state.souls), fn(pair) {
        let #(id, soul_subject) = pair
        let who = soul.who_am_i(soul_subject)
        let identity = soul.identity_strength(soul_subject)
        let changing = soul.am_i_changing(soul_subject)

        log.info(
          "VIVA-"
            <> int.to_string(id)
            <> ": Personality: "
            <> reflexivity.trait_to_string(who.dominant_trait)
            <> " | Identity strength: "
            <> float_to_str(identity, 3)
            <> " | Stability: "
            <> float_to_str(who.stability, 3)
            <> " | Currently changing: "
            <> bool_to_str(changing),
          [],
        )
      })
    }
    False -> {
      log.warning("No souls survived the simulation.", [])
    }
  }
}

// =============================================================================
// HELPERS
// =============================================================================

@internal
pub fn float_to_str(f: Float, decimals: Int) -> String {
  let multiplier = case decimals {
    1 -> 10
    2 -> 100
    3 -> 1000
    _ -> 100
  }
  let abs_f = case f <. 0.0 {
    True -> 0.0 -. f
    False -> f
  }
  let scaled = float.round(abs_f *. int.to_float(multiplier))
  let int_part = scaled / multiplier
  let dec_part = scaled % multiplier

  let sign = case f <. 0.0 {
    True -> "-"
    False -> ""
  }
  let int_str = int.to_string(int_part)
  let dec_str = int.to_string(dec_part)
  let padded_dec = string.pad_start(dec_str, decimals, "0")

  sign <> int_str <> "." <> padded_dec
}

fn bool_to_str(b: Bool) -> String {
  case b {
    True -> "yes"
    False -> "no"
  }
}
