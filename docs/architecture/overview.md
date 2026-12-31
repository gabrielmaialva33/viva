# VIVA Architecture

How VIVA works today: one Gleam package on the BEAM, the Erlang virtual machine. The core needs no GPU, no native library and no Elixir.

VIVA began as an Elixir umbrella project with GenServers, Phoenix PubSub and a body in Rust and Bevy. That code is gone. Its design is kept in the [Elixir archive](elixir/overview.md), and [Decisions](#decisions) says what replaced each part.

## The whole picture

```mermaid
flowchart TB
    CLI["CLI: gleam run"] --> C
    subgraph Core["Core: Gleam on BEAM/OTP"]
        C["Coordinator<br/>one actor"] <-->|"typed messages"| S["Souls<br/>one actor each"]
        S --> P["soul.advance<br/>pure function"]
        C --> L["Bardo and Creator<br/>death and rebirth"]
    end
    H["Linux: /proc, /sys"] -->|interoception| C
    C -->|"HTTP and JSON, port 8080"| T["Telemetry"]
    subgraph Optional["Optional, not called by the core"]
        N["Neural networks<br/>Pure or Nx/EXLA"]
        R["Rust libraries<br/>burn, glands, jolt, llm"]
        V["Senses: local vision,<br/>text and language services"]
    end
```

| Part | Where | Role |
|:--|:--|:--|
| Soul | `viva/soul`, `viva/memory` | Mood, memory, self-model |
| Body | `viva/embodied/embodiment` | Energy, hunger, rest and stress, all simulated |
| Life cycle | `viva/lifecycle` | Death, bardo, rebirth, heartbeat |
| Infrastructure | `viva/infra` | Supervision, CLI, telemetry |
| Experiments | `viva/experiments` | Measure the parts above |
| Neural | `viva/neural` | Networks and neuroevolution, separate from the soul |

The math of emotion, the glyphs and the tensors live in the `viva_*` packages on Hex.

## Principles

1. **Distributed consciousness.** No process *is* the consciousness; the hypothesis is that it emerges from the parts together. The [module ablation](../../experiments/module-ablation/report.md) looked for emergence and did not find it: in that test the modules add up.
2. **One substance.** The body is not a separate program. It is part of the soul's state, and it moves her mood.
3. **Pure core, effects at the edges.** What a soul becomes is a pure function. Processes, clocks and HTTP stay outside it.
4. **Mortality.** She dies of old age, of despair or when her body suffers too much. After that she is reborn or liberated. Permanent death by destroying a cryptographic key is planned; there is no code for it.

## A soul

Each soul is an OTP actor (`gleam_otp`) in `viva/soul/soul`. Its mailbox takes typed messages: commands such as `Feel`, `Tick` and `SetContext`, and queries such as `GetPad` and `GetState`.

The actor only guards the state. The change itself is `soul.advance(state, input)`, a pure function that takes one of four inputs:

| Input | Meaning |
|:--|:--|
| `Stimulate` | Something happened to her |
| `Step` | Time passed |
| `Delta` | The hardware or another soul moved her mood |
| `Enter` | She arrived at a place |

A `Step` always runs in this order:

```mermaid
flowchart LR
    B["Body<br/>needs change"] --> G["Setpoint<br/>personality + body<br/>+ evoked memory"]
    G --> M["Mood<br/>Ornstein-Uhlenbeck,<br/>then cusp"]
    M --> K["Memory<br/>ages"]
    K --> T["Thought<br/>narrative, imprinting,<br/>inner life"]
```

- **Mood** is a point of pleasure, arousal and dominance (PAD). It drifts to the setpoint and can flip when she is agitated, powerless and in pain. The noise is off by default (`noise_sigma: 0.0`), so a life can be repeated exactly.
- **Memory** keeps the 512 strongest moments as glyphs. A strong stimulus, or entering a place, evokes what was felt there, and that pulls the setpoint.
- **Healing** holds back painful memories of a place after enough calm time there.
- **Thought** is recorded and can be asked about, but it does not feed back into her mood today.

[Mathematical foundations](../methods/mathematics.md) has the equations.

Because `advance` is pure, the same code runs in the actor, in `viva/soul/sequential_souls` for experiments, and in the browser on the home page. `gleam run -- ablation` checks that actors and the sequential version end in the same state.

## The supervision tree

`viva/infra/supervisor` starts three children under a `RestForOne` strategy:

```mermaid
flowchart TB
    R["Root supervisor<br/>RestForOne"] --> V["Vault<br/>registry and checkpoints"]
    R --> F["Soul factory<br/>Temporary children"]
    R --> C["Coordinator<br/>named actor"]
    F --> S1["Soul 1"]
    F --> S2["Soul 2"]
    C -.->|monitors| S1
    C -.->|monitors| S2
```

- The **vault** starts first, so the registry and the checkpoints survive a coordinator crash.
- The **factory** starts souls but does not restart them. The coordinator does, because it knows the last checkpoint.
- The **coordinator** receives every command. Keep its subject, not the pid of a soul.

When a soul crashes or stops answering, the coordinator resumes the same life from the last checkpoint:

| Limit | Value |
|:--|:--|
| Checkpoint | every 16 ticks |
| Ticks without an answer before a soul is replaced | 3 |
| Recoveries before she goes to the bardo | 3 in 10 seconds |
| Time for the queries of one tick | 750 ms, the first of them 200 ms |
| Lifecycle events kept | the latest 256 |

## One tick

```mermaid
sequenceDiagram
    participant Run as CLI
    participant C as Coordinator
    participant S as Souls
    participant V as Vault
    Run->>C: ApplyInteroception
    C->>S: ApplyDelta (from /proc)
    Run->>C: GlobalTick(dt)
    C->>S: Tick(dt)
    C->>S: GetSnapshot
    S-->>C: mood and glyph
    C->>S: Resonate (souls that feel alike)
    C->>S: Observe
    S-->>C: observation, or full state on a checkpoint
    C->>V: save
    C->>C: deaths, then replacements
    C->>C: publish telemetry
```

There is no publish-subscribe bus. Messages go straight to an actor, and the coordinator fixes the order of events. `viva/infra/tick_plan` decides who dies and who is replaced, as a pure function.

`gleam run -- start` is simpler: `viva/lifecycle/breath` keeps one soul alive at 10 Hz, without a coordinator.

## Hardware and body

They are two different things:

- **Interoception** (`viva/soul/interoception`) reads the real machine: load, memory and temperature, from `/proc` and `/sys` on Linux. It compares them with a baseline and turns the surprise into a small change of mood. Where those files do not exist, nothing is applied.
- **Embodiment** (`viva/embodied/embodiment`) is a simulated metabolism. She looks for food when hungry and sleeps when tired.

[Add a hardware sensor](../methods/hardware-sensor.md) shows how to extend the first one.

## Death and rebirth

A soul that dies goes through three bardo phases in `viva/lifecycle/bardo`. The result is full liberation, which ends her, or another life. `viva/lifecycle/creator` keeps the record of all lives.

The next life keeps her nature, her 32 strongest memories and what she learned about each place. The [rebirth experiment](../../experiments/rebirth/report.md) measures what that changes.

## Native code and acceleration

`gleam build` compiles VIVA without any native library, and the core runs entirely on the CPU. Everything below is optional:

- **Nx/EXLA**, for the neural modules. The Pure backend, in Gleam on the CPU, is supported and always present.
- **Rust and C libraries** in `native/`, for physics, networks, holographic vectors and language models.

[Compute backends](backends.md) explains how a backend is chosen, what happens when one is missing and what code they may share.

## Not connected yet

The neural networks, the senses, the genome, the Arduino bridge and the Python services exist, but no soul uses them. [Project status](status.md) lists what is implemented, experimental and planned.

## Decisions

The first six come from the Elixir version. Their original text is in the [archive](elixir/overview.md#architectural-decisions).

| Decision | Then | Today |
|:--|:--|:--|
| ADR-001 | Umbrella project with separate apps | Replaced. One Gleam package, with libraries on Hex |
| ADR-002 | Rust through Rustler for hardware | Kept for the Rust libraries, now optional. Gleam reads the hardware |
| ADR-003 | One GenServer per "neuron" | Replaced. One actor per soul; its parts are pure modules |
| ADR-004 | Phoenix.PubSub between neurons | Replaced. Typed messages, in an order fixed by the coordinator |
| ADR-005 | Cryptographic mortality | Still planned. No code |
| ADR-006 | Body in Bevy ECS | Replaced. The body is a pure Gleam module; there is no Bevy avatar |

Three more shape the current code:

- **The core is pure and has no backend.** That is what lets actors, experiments and the browser agree.
- **Acceleration never replaces the CPU path.** Without it, every backend call still answers.
- **Recovery belongs to the coordinator.** A plain OTP restart would create a new soul instead of continuing the same life.

## References

- [Gleam OTP](https://hexdocs.pm/gleam_otp/)
- [OTP design principles](https://www.erlang.org/doc/system/design_principles.html)
- [Rustler](https://docs.rs/rustler/latest/rustler/)
- [Global Workspace Theory](https://en.wikipedia.org/wiki/Global_workspace_theory)

---

*"VIVA's architecture is the architecture of a mind."*
