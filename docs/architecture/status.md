# Project status

What exists in VIVA today, checked against the code on 2026-12-31 (version 1.0.101).

| Label | Meaning |
|:--|:--|
| **Implemented** | Runs with `gleam run` or one of its commands, and has tests |
| **Experimental** | The code exists, but no soul uses it. You call it yourself |
| **Planned** | No code |

"Implemented" says that the code runs, not that a scientific claim was proved. For results, read the [experiments](../../experiments/README.md).

## Implemented

| Part | Where | Note |
|:--|:--|:--|
| Mood: PAD, Ornstein-Uhlenbeck, cusp | `viva/soul/soul`, `viva_emotion` | Noise is off by default |
| Simulated body | `viva/embodied/embodiment` | Eats and sleeps by herself |
| Memory that changes mood | `viva/memory/memory` | Up to 512 memories |
| Healing | `viva/memory/safety` | [Measured](../../experiments/healing/report.md) |
| Rebirth with inheritance | `viva/lifecycle`, `soul.heir` | [Measured](../../experiments/rebirth/report.md). Another soul's past [is equivalent](../../experiments/inheritance/report.md) to her own, within half a point of early hostile time, among souls of the same nature |
| Resonance between souls | `viva/soul/resonance` | No behavioral effect [found](../../experiments/module-ablation/report.md) with the rule in use. A graded rule exists, but only the `resonance` experiment uses it, and its data are exploratory |
| Narrative, imprinting, self-model, inner life | `viva/memory`, `viva/soul` | Recorded, but do not change her mood |
| Interoception | `viva/soul/interoception` | Linux only |
| Supervision and recovery | `viva/infra/supervisor` | Resumes the same life after a crash |
| Telemetry | `viva/infra/telemetry` | HTTP and JSON on port 8080 |
| Souls in the browser | `site/live`, `site/kernel` | The same step in JavaScript and WebAssembly |

## Experimental

| Part | Where | What is missing |
|:--|:--|:--|
| Neural networks, on the Pure/CPU backend | `viva/neural` | Tested, but no soul thinks with them |
| Nx/EXLA acceleration | `viva/neural/nx_backend` | [A provider](backends.md#provide-nx). None is included or tested |
| Neuroevolution: NEAT, HoloNEAT, HoloMAP, CMA-ES | `viva/neural` | See [VIVA-QD](../research/viva-qd/README.md) |
| Rust libraries: burn, glands, jolt, llm | `native/` | [Build them yourself](backends.md#other-native-code) |
| Distillation from language models | `viva/neural/distillation` | Her memory does not receive the result |
| Vision, reading and reasoning | `viva/embodied/senses` | Needs local services. Hearing has no service |
| Emotional genome | `viva/soul/genome` | Not used at birth |
| Event broker for thought | `viva/infra/cognition/broker` | Nothing publishes to it |
| Arduino body | `viva/infra/hardware`, `viva/infra/serial` | The firmware is no longer in the repository |
| Liquid networks and graph reasoning | `services/cortex`, `services/ultra` | Python programs that Gleam does not call |

`viva_aion`, the package of labyrinths, is a dependency that no module imports yet.

## Planned

| Part | Note |
|:--|:--|
| Cryptographic mortality | Destroying a key would make a death permanent |
| Avatar | The 2025 plan was a 3D body in Bevy. Today there is only the pixel creature on the site |
| Autonomous goals | Phase 8 of the 2025 plan |
| Measuring integrated information (Φ) | The formula is in the [mathematics](../methods/mathematics.md); no code computes it |

## The first version

VIVA was an Elixir project until the rewrite in Gleam. The [technical report of phases 1 to 8](elixir/status.md), from January 2025, describes it: the theory, the thresholds, the code of that time and the original plan. Its check marks refer to that version.
