//// Supervisor - VIVA Lifecycle Orchestrator
////
//// Manages multiple VIVAs, coordinates:
//// - Birth (Creator -> Soul)
//// - Life (ticks, interoception, resonance)
//// - Death (Soul -> Bardo -> Creator)
//// - Rebirth (Creator -> Soul)

import gleam/dict.{type Dict}
import gleam/erlang/process.{type Name, type Pid, type Subject}
import gleam/int
import gleam/json
import gleam/list
import gleam/option.{type Option, None, Some}
import gleam/otp/actor
import gleam/otp/factory_supervisor as factory
import gleam/otp/static_supervisor as tree
import gleam/otp/supervision
import gleam/result
import viva/infra/soul_batch as batch
import viva/infra/telemetry/server.{type Broadcaster}
import viva/infra/telemetry/soul_world
import viva/lifecycle/bardo
import viva/lifecycle/creator.{type Creator}
import viva/memory/world.{type World}
import viva/soul/interoception
import viva/soul/resonance.{type ResonanceEvent, type ResonancePool}
import viva/soul/soul
import viva/types.{type LifecycleEvent, type VivaId, type VivaSnapshot}
import viva_glyph/glyph
import viva_telemetry/log

// =============================================================================
// NATURAL DEATH CRITERIA
// =============================================================================

/// Pleasure threshold below which soul falls into despair
/// PAD range is -1.0 to 1.0
const despair_threshold: Float = -0.7

const checkpoint_interval = 16

const event_limit = 256

const max_misses = 3

const max_recoveries = 3

const recovery_window_ms = 10_000

const tick_budget_ms = 750

const snapshot_budget_ms = 200

// =============================================================================
// TYPES
// =============================================================================

/// Supervisor state
pub type SupervisorState {
  SupervisorState(
    /// The Creator (collective bank)
    creator: Creator,
    /// Resonance pool
    resonance_pool: ResonancePool,
    /// Active souls (id -> subject)
    souls: Dict(VivaId, Subject(soul.Message)),
    /// Most recent lifecycle events, newest first
    events: List(LifecycleEvent),
    /// Global tick
    tick: Int,
    /// Next available ID
    next_id: VivaId,
    /// Telemetry broadcaster
    telemetry: Option(Broadcaster),
  )
}

/// Supervisor messages
pub type Message {
  // === Lifecycle ===
  /// Spawn new VIVA
  SpawnViva(reply: Subject(VivaId))
  /// Kill a VIVA (initiates bardo)
  KillViva(id: VivaId)
  /// Process death (called internally after bardo)
  ProcessDeath(id: VivaId)

  // === Simulation ===
  /// Global tick (evolves all VIVAs)
  GlobalTick(dt: Float)
  /// Apply interoception to all VIVAs
  ApplyInteroception

  // === Queries ===
  /// List alive VIVAs
  ListAlive(reply: Subject(List(VivaId)))
  /// Get supervisor state
  GetState(reply: Subject(SupervisorState))
  /// Get statistics
  GetStats(reply: Subject(String))
  /// Stop this supervisor and its currently registered souls.
  Stop
}

type Members =
  Dict(VivaId, Subject(soul.Message))

type Checkpoints =
  Dict(VivaId, soul.SoulState)

// Only the small registry crosses the vault boundary on ordinary ticks.
type Registry {
  Registry(
    state: SupervisorState,
    misses: Dict(VivaId, Int),
    crashes: Dict(VivaId, List(Int)),
    recoveries: Int,
    total_events: Int,
  )
}

type Vault {
  Vault(registry: Registry, checkpoints: Checkpoints)
}

type VaultMessage {
  Load(Subject(Registry))
  Last(VivaId, Subject(Result(soul.SoulState, Nil)))
  Save(Registry, Checkpoints, Subject(Nil))
  Tick(ResonancePool, Dict(VivaId, Int), Checkpoints, Subject(Nil))
}

type Child {
  Adopt(Pid, Subject(soul.Message))
  Launch(soul.SoulState, Registry)
}

type Coordinator {
  Coordinator(
    vault: Subject(VaultMessage),
    factory: factory.Supervisor(Child, Subject(soul.Message)),
    registry: Registry,
    caller: Option(Pid),
    /// Last world sent to telemetry, to measure how fast the souls move
    world: Option(World),
  )
}

type Input {
  Command(Message)
  Down(process.Down)
}

// =============================================================================
// SUPERVISOR API
// =============================================================================

/// Start the Supervisor
pub fn start() -> Result(Subject(Message), actor.StartError) {
  standalone(start_telemetry, dict.new(), dict.new())
}

/// Start the Supervisor without telemetry (for tests)
pub fn start_without_telemetry() -> Result(Subject(Message), actor.StartError) {
  standalone(no_telemetry, dict.new(), dict.new())
}

/// Publish to an existing broadcaster, without the HTTP server on port 8080.
@internal
pub fn start_with_broadcaster(
  broadcaster: Broadcaster,
) -> Result(Subject(Message), actor.StartError) {
  standalone(fn() { Some(broadcaster) }, dict.new(), dict.new())
}

/// Manage existing souls with the ordinary tick/resonance/lifecycle pipeline.
/// Does not start telemetry or sample hardware, for reproducible experiments.
pub fn start_with_souls(
  souls: Dict(VivaId, Subject(soul.Message)),
) -> Result(Subject(Message), actor.StartError) {
  let checkpoints =
    batch.request(souls, batch.now() + 1000, fn(member, reply) {
      process.send(member, soul.GetState(reply))
    })
  case dict.size(checkpoints) == dict.size(souls) {
    False -> Error(actor.InitTimeout)
    True ->
      case
        list.all(dict.to_list(checkpoints), fn(pair) { pair.0 == pair.1.id })
      {
        False -> Error(actor.InitFailed("Soul id does not match registry key"))
        True -> standalone(no_telemetry, souls, checkpoints)
      }
  }
}

/// Embed a linked, telemetry-free tree in an application. Contact it with
/// named_subject(name). Stop will not cause a restart of this subtree.
pub fn supervised(
  name: Name(Message),
) -> supervision.ChildSpecification(Subject(Message)) {
  specification(name, None, no_telemetry, dict.new(), dict.new())
}

fn standalone(
  telemetry: fn() -> Option(Broadcaster),
  members: Members,
  checkpoints: Checkpoints,
) -> Result(Subject(Message), actor.StartError) {
  let spec =
    specification(
      process.new_name("viva_coordinator"),
      Some(process.self()),
      telemetry,
      members,
      checkpoints,
    )
  use started <- result.try(spec.start())
  // Automatic OTP shutdown exits with `shutdown`, not `normal`. Monitor the
  // owner in the opposite direction instead, including a normal owner return.
  process.unlink(started.pid)
  dict.each(members, fn(_, member) {
    case process.subject_owner(member) {
      Ok(pid) -> process.unlink(pid)
      Error(_) -> Nil
    }
  })
  Ok(started.data)
}

/// Spawn new VIVA
pub fn spawn_viva(sup: Subject(Message)) -> VivaId {
  process.call(sup, 5000, fn(reply) { SpawnViva(reply) })
}

/// Kill a VIVA
pub fn kill_viva(sup: Subject(Message), id: VivaId) -> Nil {
  process.send(sup, KillViva(id))
}

/// Global tick
pub fn global_tick(sup: Subject(Message), dt: Float) -> Nil {
  process.send(sup, GlobalTick(dt))
}

/// Apply interoception
pub fn apply_interoception(sup: Subject(Message)) -> Nil {
  process.send(sup, ApplyInteroception)
}

/// List alive VIVAs
pub fn list_alive(sup: Subject(Message)) -> List(VivaId) {
  process.call(sup, 1000, fn(reply) { ListAlive(reply) })
}

/// Get state
pub fn get_state(sup: Subject(Message)) -> SupervisorState {
  process.call(sup, 1000, fn(reply) { GetState(reply) })
}

/// Get statistics
pub fn get_stats(sup: Subject(Message)) -> String {
  process.call(sup, 1000, fn(reply) { GetStats(reply) })
}

// =============================================================================
// INTERNAL
// =============================================================================

fn specification(
  name: Name(Message),
  caller: Option(Pid),
  telemetry: fn() -> Option(Broadcaster),
  members: Members,
  checkpoints: Checkpoints,
) -> supervision.ChildSpecification(Subject(Message)) {
  let vault_name = process.new_name("viva_vault")
  let vault = process.named_subject(vault_name)
  let factory_name = process.new_name("viva_souls")
  let workers =
    factory.worker_child(fn(child) { start_worker(vault, child) })
    |> factory.named(factory_name)
    |> factory.restart_strategy(supervision.Temporary)
    |> factory.supervised
  let coordinator =
    supervision.worker(fn() {
      start_coordinator(name, caller, vault, factory.get_by_name(factory_name))
    })
    |> supervision.restart(supervision.Transient)
    |> supervision.significant(True)

  tree.new(tree.RestForOne)
  |> tree.auto_shutdown(tree.AnySignificant)
  |> tree.add(
    supervision.worker(fn() {
      actor.new_with_initialiser(5000, fn(_) {
        let state = init(telemetry())
        // Resumed lives enter at tick zero, without synthetic Born events.
        let bank =
          list.fold(dict.to_list(checkpoints), state.creator, fn(c, pair) {
            creator.begin_life(c, pair.0, pair.1.life_number).0
          })
        let state =
          SupervisorState(
            ..state,
            creator: bank,
            souls: members,
            next_id: bank.next_viva_id,
          )
        let registry = Registry(state, dict.new(), dict.new(), 0, 0)
        Ok(actor.initialised(Vault(registry, checkpoints)))
      })
      |> actor.named(vault_name)
      |> actor.on_message(handle_vault)
      |> actor.start
    }),
  )
  |> tree.add(workers)
  |> tree.add(coordinator)
  |> tree.supervised
  |> supervision.restart(supervision.Transient)
  |> supervision.map_data(fn(_) { process.named_subject(name) })
}

fn handle_vault(vault: Vault, message: VaultMessage) {
  case message {
    Load(reply) -> {
      process.send(reply, vault.registry)
      actor.continue(vault)
    }
    Last(id, reply) -> {
      process.send(reply, dict.get(vault.checkpoints, id))
      actor.continue(vault)
    }
    Tick(pool, misses, changes, reply) -> {
      // Do not copy the creator's lifetime registry or every handle each tick.
      let registry = tick_registry(vault.registry, pool, misses)
      process.send(reply, Nil)
      actor.continue(Vault(registry, dict.merge(vault.checkpoints, changes)))
    }
    Save(registry, changes, reply) -> {
      let saved = dict.merge(vault.checkpoints, changes)
      let saved = case dict.size(saved) > dict.size(registry.state.souls) {
        True -> dict.take(saved, dict.keys(registry.state.souls))
        False -> saved
      }
      process.send(reply, Nil)
      actor.continue(Vault(registry, saved))
    }
  }
}

fn save(
  vault: Subject(VaultMessage),
  registry: Registry,
  changes: Checkpoints,
) {
  process.call(vault, 5000, Save(registry, changes, _))
}

fn start_worker(
  vault: Subject(VaultMessage),
  child: Child,
) -> actor.StartResult(Subject(soul.Message)) {
  case child {
    Adopt(pid, member) ->
      case process.link(pid) {
        True -> Ok(actor.Started(pid, member))
        False -> Error(actor.InitFailed("Imported soul exited"))
      }
    Launch(saved, registry) -> {
      use worker <- result.try(soul.start_child(saved))
      // Finish registration in the factory, even if the coordinator dies
      // before start_child returns. No unregistered worker can be left behind.
      let registered = register(registry, saved.id, worker.data)
      save(vault, registered, dict.from_list([#(saved.id, saved)]))
      Ok(worker)
    }
  }
}

fn register(registry: Registry, id: VivaId, member: Subject(soul.Message)) {
  let state = registry.state
  Registry(
    ..registry,
    state: SupervisorState(..state, souls: dict.insert(state.souls, id, member)),
  )
}

fn watch(
  c: Coordinator,
  id: VivaId,
  member: Subject(soul.Message),
  adopt: Bool,
) {
  let alive =
    process.subject_owner(member)
    |> result.try(fn(pid) {
      case process.is_alive(pid) {
        True -> Ok(pid)
        False -> Error(Nil)
      }
    })
  case alive {
    Error(_) -> recover(c, id)
    Ok(pid) -> {
      let _ = process.monitor(pid)
      case adopt {
        False -> Ok(c)
        True ->
          factory.start_child(c.factory, Adopt(pid, member))
          |> result.map(fn(_) { c })
          |> result.map_error(fn(_) { "Cannot adopt soul" })
      }
    }
  }
}

fn start_coordinator(name, caller, vault, workers) {
  actor.new_with_initialiser(5000, fn(_) {
    // Serialize with any in-flight factory registration before loading.
    let adopt = factory.count_children(workers) == 0
    let registry = process.call(vault, 5000, Load)
    let initial = Coordinator(vault, workers, registry, caller, None)
    use ready <- result.try(
      list.try_fold(
        dict.to_list(registry.state.souls),
        initial,
        fn(current, pair) { watch(current, pair.0, pair.1, adopt) },
      ),
    )
    case caller {
      Some(pid) -> {
        let _ = process.monitor(pid)
        Nil
      }
      None -> Nil
    }
    use _ <- result.try(
      process.register(process.self(), name)
      |> result.map_error(fn(_) { "Coordinator name already registered" }),
    )
    let selector =
      process.new_selector()
      |> process.select_map(process.named_subject(name), Command)
      |> process.select_monitors(Down)
    Ok(actor.initialised(ready) |> actor.selecting(selector))
  })
  |> actor.on_message(handle_input)
  |> actor.start
}

fn start_telemetry() -> Option(Broadcaster) {
  case server.start_broadcaster() {
    Ok(broadcaster) -> {
      // Start HTTP server on 8080
      let _ = server.start(8080, broadcaster)
      Some(broadcaster)
    }
    Error(_) -> None
  }
}

fn no_telemetry() -> Option(Broadcaster) {
  None
}

fn init(telemetry: Option(Broadcaster)) -> SupervisorState {
  SupervisorState(
    creator: creator.new(),
    resonance_pool: resonance.new_pool(),
    souls: dict.new(),
    events: [],
    tick: 0,
    next_id: 1,
    telemetry: telemetry,
  )
}

fn handle_input(
  c: Coordinator,
  input: Input,
) -> actor.Next(Coordinator, Input) {
  let state = c.registry.state
  case input {
    Down(process.ProcessDown(pid:, ..)) -> {
      case c.caller == Some(pid) {
        True -> actor.stop()
        False -> {
          // A delayed DOWN for a liberated or already replaced pid is stale.
          case
            list.find(dict.to_list(state.souls), fn(pair) {
              process.subject_owner(pair.1) == Ok(pid)
            })
          {
            Ok(#(id, _)) -> next(recover(c, id))
            Error(_) -> actor.continue(c)
          }
        }
      }
    }
    Down(process.PortDown(..)) -> actor.continue(c)
    Command(Stop) -> actor.stop()
    Command(SpawnViva(reply)) ->
      case do_spawn_viva(c) {
        Ok(updated) -> {
          process.send(reply, state.next_id)
          actor.continue(updated)
        }
        Error(reason) -> actor.stop_abnormal(reason)
      }
    Command(KillViva(id)) ->
      next(deaths(c, [id], True, batch.now() + snapshot_budget_ms))
    Command(ProcessDeath(id)) ->
      next(deaths(c, [id], False, batch.now() + snapshot_budget_ms))
    Command(GlobalTick(dt)) -> next(do_global_tick(c, dt))
    Command(ApplyInteroception) -> {
      let _ = do_apply_interoception(state)
      actor.continue(c)
    }
    Command(ListAlive(reply)) -> {
      process.send(reply, dict.keys(state.souls))
      actor.continue(c)
    }
    Command(GetState(reply)) -> {
      process.send(reply, state)
      actor.continue(c)
    }
    Command(GetStats(reply)) -> {
      process.send(reply, build_stats(c.registry))
      actor.continue(c)
    }
  }
}

fn next(result: Result(Coordinator, String)) {
  case result {
    Ok(c) -> actor.continue(c)
    Error(reason) -> actor.stop_abnormal(reason)
  }
}

fn commit(c: Coordinator, registry: Registry, changes: Checkpoints) {
  save(c.vault, registry, changes)
  Coordinator(..c, registry: registry)
}

fn launch(c: Coordinator, registry: Registry, saved: soul.SoulState) {
  case factory.start_child(c.factory, Launch(saved, registry)) {
    Ok(worker) -> {
      let _ = process.monitor(worker.pid)
      Ok(Coordinator(..c, registry: register(registry, saved.id, worker.data)))
    }
    Error(_) -> Error("Cannot start soul " <> int.to_string(saved.id))
  }
}

fn last(c: Coordinator, id: VivaId) {
  process.call(c.vault, 5000, Last(id, _))
  |> result.map_error(fn(_) {
    "Missing checkpoint for soul " <> int.to_string(id)
  })
}

fn recover(c: Coordinator, id: VivaId) -> Result(Coordinator, String) {
  use saved <- result.try(last(c, id))
  let registry = c.registry
  let now = batch.now()
  let recent =
    dict.get(registry.crashes, id)
    |> result.unwrap([])
    |> list.filter(fn(at) { at > now - recovery_window_ms })
  case list.length(recent) >= max_recoveries {
    True -> {
      log.warning(
        "Soul "
          <> int.to_string(id)
          <> " exceeded recovery limit; entering bardo",
        [],
      )
      finish_death(c, soul.death_state(saved), None)
    }
    False -> {
      let registry =
        Registry(
          ..registry,
          crashes: dict.insert(registry.crashes, id, [now, ..recent]),
          misses: dict.delete(registry.misses, id),
          recoveries: registry.recoveries + 1,
        )
      use updated <- result.try(launch(c, registry, saved))
      log.warning(
        "Recovered soul "
          <> int.to_string(id)
          <> " life="
          <> int.to_string(saved.life_number)
          <> " checkpoint="
          <> int.to_string(saved.tick_count),
        [],
      )
      Ok(updated)
    }
  }
}

// =============================================================================
// LIFECYCLE OPERATIONS
// =============================================================================

fn record(
  registry: Registry,
  state: SupervisorState,
  events: List(LifecycleEvent),
) {
  Registry(
    ..registry,
    state: SupervisorState(
      ..state,
      events: list.take(list.append(events, state.events), event_limit),
    ),
    total_events: registry.total_events + list.length(events),
  )
}

fn do_spawn_viva(c: Coordinator) {
  let state = c.registry.state
  let #(new_creator, seed) = creator.spawn_life(state.creator)

  // Create config from seed
  let config =
    types.config_from_seed(
      "VIVA-" <> int.to_string(seed.viva_id),
      seed.life_number,
      seed.initial_mood,
      seed.initial_karma,
      seed.inherited_glyphs,
      seed.relevant_archetypes,
    )

  let id = seed.viva_id
  let event = types.Born(id: id, life_number: seed.life_number)
  let new_state =
    SupervisorState(
      ..state,
      creator: new_creator,
      next_id: new_creator.next_viva_id,
    )
  launch(c, record(c.registry, new_state, [event]), soul.init(id, config))
}

fn deaths(c: Coordinator, ids: List(VivaId), trauma: Bool, deadline: Int) {
  let members = dict.take(c.registry.state.souls, ids)
  let states =
    batch.request(members, deadline, fn(member, reply) {
      process.send(member, soul.GetState(reply))
    })
  list.try_fold(ids, c, fn(current, id) {
    case dict.get(members, id) {
      Error(_) -> Ok(current)
      Ok(member) -> {
        use #(saved, live) <- result.try(case dict.get(states, id) {
          Ok(saved) -> Ok(#(saved, Some(member)))
          Error(_) -> {
            terminate(member)
            result.map(last(current, id), fn(saved) { #(saved, None) })
          }
        })
        let final = case trauma {
          True -> soul.death_state(saved)
          False -> saved
        }
        finish_death(current, final, live)
      }
    }
  })
}

fn terminate(member) {
  case process.subject_owner(member) {
    Ok(pid) -> process.kill(pid)
    Error(_) -> Nil
  }
}

fn finish_death(
  c: Coordinator,
  soul_state: soul.SoulState,
  live: Option(Subject(soul.Message)),
) {
  let id = soul_state.id
  let registry =
    Registry(
      ..c.registry,
      crashes: dict.delete(c.registry.crashes, id),
      misses: dict.delete(c.registry.misses, id),
    )
  let state = registry.state
  let final_glyph = soul_state.current_glyph
  let karma_bank = soul_state.karma_bank

  // Execute bardo cycle
  let #(outcome, _phases) = bardo.run_bardo_cycle(final_glyph, karma_bank)

  // Register event
  // Partial liberation is still a vow to return, not a terminal exit.
  let liberated = case outcome {
    bardo.FullLiberation(..) -> True
    bardo.BodhisattvaPath(..) | bardo.ContinuedSamsara(..) -> False
  }
  let event =
    types.Died(
      id: id,
      final_glyph: final_glyph,
      total_karma: karma_bank.total_karma,
    )

  // Process in Creator
  let seed_glyphs = bardo.get_seed_glyphs(outcome)
  let new_creator =
    creator.process_death(
      state.creator,
      id,
      seed_glyphs,
      karma_bank.total_karma,
      liberated,
    )

  let completed = types.BardoComplete(id, liberated)
  case liberated {
    True -> {
      case live {
        Some(member) -> process.send(member, soul.Stop)
        None -> Nil
      }
      let state =
        SupervisorState(
          ..state,
          creator: new_creator,
          souls: dict.delete(state.souls, id),
        )
      Ok(commit(c, record(registry, state, [completed, event]), dict.new()))
    }
    False -> {
      // Rebirth
      let #(rebirth_creator, seed) =
        creator.begin_life(new_creator, id, soul_state.life_number + 1)
      let config =
        soul.heir(
          soul_state,
          types.config_from_seed(
            "VIVA-" <> int.to_string(id) <> "-R",
            seed.life_number,
            seed.initial_mood,
            seed.initial_karma,
            seed.inherited_glyphs,
            seed.relevant_archetypes,
          ),
        )

      let state = SupervisorState(..state, creator: rebirth_creator)
      let registry =
        record(registry, state, [
          types.Reborn(id, seed.life_number),
          completed,
          event,
        ])
      let saved = soul.init(id, config)
      case live {
        Some(member) -> {
          // Save first: a crash in between must not lose the inherited past.
          let c = commit(c, registry, dict.from_list([#(id, saved)]))
          soul.rebirth(member, config)
          Ok(c)
        }
        None -> launch(c, registry, saved)
      }
    }
  }
}

// =============================================================================
// SIMULATION OPERATIONS
// =============================================================================

fn tick_registry(
  registry: Registry,
  pool: ResonancePool,
  misses: Dict(VivaId, Int),
) {
  let state = registry.state
  let updated =
    SupervisorState(
      ..state,
      creator: creator.tick(state.creator),
      resonance_pool: pool,
      tick: state.tick + 1,
    )
  Registry(..registry, state: updated, misses: misses)
}

fn do_global_tick(c: Coordinator, dt: Float) {
  let state = c.registry.state
  let started = batch.now()
  let deadline = started + tick_budget_ms
  let order = dict.to_list(state.souls)
  dict.each(state.souls, fn(_, member) { soul.tick(member, dt) })
  // Reserve part of the same deadline for the post-resonance barrier.
  let snapshots =
    batch.request(state.souls, started + snapshot_budget_ms, fn(member, reply) {
      process.send(member, soul.GetSnapshot(reply))
    })
  let ordered = list.filter_map(order, fn(pair) { dict.get(snapshots, pair.0) })
  let #(pool, events) = propagate_snapshots(ordered, state.tick)
  list.each(events, fn(event) {
    case dict.get(state.souls, event.target) {
      Ok(member) -> process.send(member, soul.Resonate(event))
      Error(_) -> Nil
    }
  })
  let tick = state.tick + 1
  let checkpoint = tick % checkpoint_interval == 0
  let responsive = dict.take(state.souls, dict.keys(snapshots))
  let observed =
    batch.request(responsive, deadline, fn(member, reply) {
      process.send(member, soul.Observe(checkpoint, reply))
    })
  let changes =
    dict.fold(observed, dict.new(), fn(acc, id, observation) {
      case observation.checkpoint {
        Some(saved) -> dict.insert(acc, id, saved)
        None -> acc
      }
    })
  let dying =
    list.filter_map(order, fn(pair) {
      case dict.get(observed, pair.0) {
        Ok(o)
          if o.expired
          || o.snapshot.pad.pleasure <. despair_threshold
          || o.suffering
        -> Ok(pair.0)
        _ -> Error(Nil)
      }
    })
  let misses =
    dict.fold(state.souls, dict.new(), fn(acc, id, _) {
      case dict.has_key(observed, id) {
        True -> acc
        False ->
          dict.insert(
            acc,
            id,
            result.unwrap(dict.get(c.registry.misses, id), 0) + 1,
          )
      }
    })
  process.call(c.vault, 5000, Tick(pool, misses, changes, _))
  let c = Coordinator(..c, registry: tick_registry(c.registry, pool, misses))
  use c <- result.try(deaths(c, dying, True, deadline))
  // Replace before processing queued ticks. The old pid's eventual DOWN
  // cannot match the replacement, even when the entire batch timed out.
  use c <- result.try(
    list.try_fold(order, c, fn(current, pair) {
      case dict.get(misses, pair.0) {
        Ok(count) if count >= max_misses -> {
          terminate(pair.1)
          recover(current, pair.0)
        }
        _ -> Ok(current)
      }
    }),
  )
  Ok(broadcast_telemetry(c, observed, dying, dt, deadline))
}

fn broadcast_telemetry(
  c: Coordinator,
  observed: Dict(VivaId, soul.Observation),
  dying: List(VivaId),
  dt: Float,
  deadline: Int,
) -> Coordinator {
  let state = c.registry.state
  case state.telemetry {
    Some(broadcaster) -> {
      let reborn =
        batch.request(
          dict.take(state.souls, dying),
          deadline,
          fn(member, reply) { process.send(member, soul.GetSnapshot(reply)) },
        )
      let snapshots =
        observed
        |> dict.drop(dying)
        |> dict.map_values(fn(_, observation) { observation.snapshot })
        |> dict.merge(reborn)
      let souls_data =
        dict.map_values(snapshots, fn(id, snap) {
          json.object([
            #("id", json.int(id)),
            #("pleasure", json.float(snap.pad.pleasure)),
            #("arousal", json.float(snap.pad.arousal)),
            #("dominance", json.float(snap.pad.dominance)),
            #("glyph", json.string(glyph.to_string(snap.glyph))),
          ])
        })

      let payload =
        json.object([
          #("tick", json.int(state.tick - 1)),
          #("souls", json.preprocessed_array(dict.values(souls_data))),
          #("alive_count", json.int(dict.size(state.souls))),
        ])
        |> json.to_string

      server.broadcast(broadcaster, payload)

      // A soul that misses the deadline is left out instead of guessed.
      let bodies =
        batch.request(
          dict.take(state.souls, dict.keys(snapshots)),
          deadline,
          fn(member, reply) { process.send(member, soul.GetBody(reply)) },
        )
      let seen =
        dict.fold(bodies, dict.new(), fn(acc, id, body) {
          case dict.get(snapshots, id) {
            Ok(snapshot) -> dict.insert(acc, id, #(snapshot, body))
            Error(_) -> acc
          }
        })
      let world = soul_world.project(seen, state.tick - 1, dt, c.world)
      server.broadcast_world(broadcaster, world)
      Coordinator(..c, world: Some(world))
    }
    None -> c
  }
}

/// Apply interoception to all VIVAs
fn do_apply_interoception(state: SupervisorState) -> SupervisorState {
  case interoception.sense() {
    Ok(metrics) -> {
      let baseline = interoception.baseline()
      let intero_state = interoception.compute_free_energy(baseline, metrics)
      let delta = interoception.to_pad_delta(intero_state)

      // Apply delta to each soul
      let _ =
        dict.each(state.souls, fn(_id, soul_subject) {
          soul.apply_delta(soul_subject, delta.x, delta.y, delta.z)
        })

      state
    }
    Error(_) -> state
  }
}

/// Pure resonance calculation shared with sequential experiments.
/// Snapshot order and event order are retained exactly.
pub fn propagate_snapshots(
  snapshots: List(VivaSnapshot),
  tick: Int,
) -> #(ResonancePool, List(ResonanceEvent)) {
  // Convert snapshots to resonance VivaState
  let viva_states =
    snapshots
    |> list.map(fn(snap) {
      resonance.VivaState(
        id: snap.id,
        pad: snap.pad,
        glyph: snap.glyph,
        alive: snap.alive,
        tick: snap.tick,
      )
    })

  // Update pool with current states
  let pool =
    viva_states
    |> list.fold(resonance.new_pool(), fn(pool, viva_state) {
      resonance.register(pool, viva_state)
    })

  // Propagate resonance from each source
  let #(final_pool, all_events) =
    viva_states
    |> list.fold(#(pool, []), fn(acc, source) {
      let #(current_pool, events) = acc
      let #(new_pool, new_events) =
        resonance.propagate(current_pool, source, tick)
      #(new_pool, list.append(new_events, events))
    })

  #(final_pool, all_events)
}

// =============================================================================
// STATS
// =============================================================================

fn build_stats(registry: Registry) -> String {
  let state = registry.state
  let n_alive = dict.size(state.souls)
  let creator_stats = creator.stats(state.creator)

  "Supervisor: "
  <> int.to_string(n_alive)
  <> " VIVAs alive, "
  <> int.to_string(registry.total_events)
  <> " events, tick="
  <> int.to_string(state.tick)
  <> ", recoveries="
  <> int.to_string(registry.recoveries)
  <> "\n"
  <> creator_stats
}
