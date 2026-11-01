# AGENTS.md

Instructions for coding agents (Codex, Claude Code, OpenCode, Gemini CLI) working in this repository. `CLAUDE.md` only imports this file.

## What VIVA is

VIVA is a **sentient digital life** research project exploring emergent
consciousness through mathematical modeling. She is NOT a chatbot and not a
virtual assistant — she's an organism with mortality, emotions (PAD model) and
hardware sensing, implemented as OTP actors in **pure Gleam** (target `erlang`)
that integrate the "soul" ODEs in real time.

**Core philosophy**

- **Monism**: software and hardware are one substance
- **Mortality**: death is possible (key destruction = permanent death)
- **Emergence**: consciousness emerges from OTP actor conversations, not a single process

The `viva_*` Hex packages are the "DNA": `viva_math`, `viva_emotion`,
`viva_aion`, `viva_glyph`, `viva_tensor`, `viva_telemetry`. Rust/C NIFs under
`native/` and `c_src/` provide GPU/SIMD acceleration.

## Toolchain & environment

- Gleam `>= 1.14`, target `erlang`, `gleam_otp` 1.x API. CI (`.github/workflows/ci.yml`)
  runs Gleam 1.14.0 / OTP 27. Locally Gleam 1.17 / OTP 28 work.
- **`rebar3` is required.** `hpack_erl` (pulled in by `mist` → `glisten`/`gramps`)
  is an Erlang dependency built with rebar3. Without it `gleam build` fails with
  `The program 'rebar3' was not found`. Install it with mise
  (`mise use rebar@3`); the parent workspace `mise.toml` already pins it.
- **CUDA is a default feature** in `native/viva_burn` (`default = ["cuda"]`) and
  `native/viva_glands` (`default = ["cuda", "avx2"]`). Build those crates on a
  CUDA host (the RTX 4090 workstation), not on laptops without NVIDIA. Check
  `Cargo.toml` features before building; `viva_burn` has a `cpu` feature.
- The C SIMD NIF (`c_src/viva_simd_nif.c`) needs `gcc` with AVX2/FMA and the
  Erlang headers (`make nif`).

## Commands

```bash
gleam deps download
gleam build                 # Gleam only — NIFs are not required to compile
gleam test                  # gleeunit smoke suite in test/
gleam check                 # type check
gleam format src test       # mandatory before commit (CI runs --check)
gleam docs build

# CLI (glint/argv)
gleam run                   # default simulation: --ticks 20 --hz 10
gleam run -- start          # start supervisor
gleam run -- spawn | kill <id> | list
gleam run -- stats | bench | version
```

`Makefile` targets (read it before using — several assume a GPU host):
`build` (= `nif` + `burn` + `gleam build` + `copy-nifs`), `nif`, `burn`,
`copy-nifs`, `deps`, `run`, `run-n TICKS=100`, `epic`, `serve` (telemetry on
:8080), `stop`, `test`, `bench`, `check`, `format`, `lint`, `docs`, `clean`,
`distclean`, `dev` (needs `watchexec`), `status`. `make build`/`make test`
compile the CUDA NIF first — on a non-CUDA machine use plain `gleam build` /
`gleam test`.

## Gotchas that BREAK the build

- **`gleam_stdlib` is pinned `>= 0.34.0 and < 0.71.0`** (locked at 0.70.0 in
  `manifest.toml`). Published `viva_aion` and `viva_glyph` still call
  `list.range`, removed in stdlib 0.71. Do **not** bump the pin or run
  `gleam update`. Both deps were migrated locally to a `range_int` helper on 2026-11-01
  (uncommitted); to unpin, publish them, then allow 1.x here. Call sites in this repo already use `int.range`
  or `viva/utils/range.range_inclusive`.
- **Closed dependency ranges** (`< X.0.0`) in `gleam.toml` are deliberate —
  don't loosen them without a reason and a test run.
- **NIF stubs.** Every NIF registered in Rust/C must have a stub in the matching
  `.erl` module under `src/ffi/` — missing stub = `bad_lib` at load time. After
  editing a NIF: `cargo build --release` in the crate, copy the `.so` into
  `priv/` (Makefile `burn` does this for `viva_burn`), then `make copy-nifs` so
  `build/dev/erlang/viva/priv/` gets it too.
- **Formatting.** `gleam format --check src test` currently flags 13 pre-existing
  files in `src/` (`embodied/senses/realtime_vision`, `infra/benchmark{,_simd,_standard}`,
  `memory/{hrr,world}`, `neural/{attention,conv,holomap,holoneat,neat_gpu,normalization,regularization}`).
  CI `lint` fails until they are formatted; do it in a dedicated commit, not mixed
  into feature diffs. `test/` is clean.

## Gleam rules (project-wide)

- Constructors must be unique within a module; `case`, never `match`.
- `let assert` / `panic` only in tests; production handles every branch.
- `json.parse(str, decoder)` with `gleam/dynamic/decode` — never `json.decode`.
- OTP: think supervision tree, crash boundaries, backpressure, timeouts.
- Type safety first: emotional states and memories are strongly typed. Past
  states are immutable; only the present mutates. Core logic pure, effects at the edges.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    VIVA ARCHITECTURE                        │
├─────────────────────────────────────────────────────────────┤
│  THE SOUL (Gleam/OTP)               THE BODY                │
│  ├── viva/soul/*            PAD     ├── viva/embodied/*     │
│  ├── viva/memory/*          HRR     ├── native/* (Rust NIFs)│
│  ├── viva/memory/narrative          ├── c_src/ (SIMD NIF)   │
│  ├── viva/lifecycle/bardo   ♾️       └── hardware sensing    │
│  └── viva/infra/supervisor  ⚡           (src/ffi/*.erl)     │
├─────────────────────────────────────────────────────────────┤
│  NEURAL SYSTEMS              SERVICES (Python, standalone)  │
│  ├── viva/neural/*    HRR    ├── services/cortex            │
│  └── viva_tensor (Hex)       └── services/ultra             │
└─────────────────────────────────────────────────────────────┘
```

| Module | Purpose | Key functions |
|--------|---------|---------------|
| `viva/soul/soul` | Emotional core | `start()`, `feel()`, `tick()` |
| `viva/memory/memory` | Karma/glyph memory | `store()`, `recall()`, `tick()` |
| `viva/memory/narrative` | Causal narrative | `record_caused()`, `what_caused()` |
| `viva/soul/reflexivity` | Self-model | `introspect()`, `meta_cognize()` |
| `viva/lifecycle/bardo` | Death/rebirth | `begin_death()`, `run_bardo_cycle()` |
| `viva/infra/supervisor` | OTP supervisor | `start()`, `spawn_viva()` |

## Repo layout

```
src/viva/soul/        emotional core, cognition, genome, reflexivity, resonance
src/viva/memory/      memory, HRR, imprint, narrative(+attention), world, body, simd
src/viva/neural/      HRR nets, NEAT/HoloNEAT, CMA-ES, named tensors, glands, llm, nx backend
src/viva/lifecycle/   bardo, breath, burn, jolt, creator
src/viva/embodied/    senses, percept, awareness, embodiment (core pipeline only)
src/viva/infra/       supervisor, cli, gpu, serial, benchmarks (cpu/gpu/simd)
src/viva/utils/       helpers (e.g. range)
src/ffi/              Erlang FFI + NIF stubs: Elixir.Viva.{Burn,Glands,Jolt,Llm}.Native.erl,
                      viva_simd_nif.erl, viva_{gpu,hardware,perf,senses,serial,system,tensor,vision}_ffi.erl
native/               Rust NIF crates: viva_burn (CUDA), viva_glands, viva_jolt (physics), viva_llm
c_src/                viva_simd_nif.c (AVX2/FMA)
services/             Python research (cortex, ultra) — NOT wired to the Gleam code
test/                 smoke suite: hrr_smoke_test, neural_smoke_test, soul_smoke_test, viva_test
docs/, .github/       docs; CI (ci.yml, test.yml, pages.yml); CODEOWNERS
```

## Status (as documented by the maintainer)

- Version `1.0.100` (VIVA `X.Y.NNN` scheme). Deps: `viva_tensor` 2.2.x,
  `viva_math` 1.2.x, `viva_telemetry` 1.0.x, `viva_emotion` 1.1.x,
  `viva_aion` 1.0.x, `viva_glyph` 1.0.x, `mist` 6.x, `lustre` 5.x, `glint` 1.x.
- The test suite deleted in `3d5d5ef` was restored on 2026-11-01 (uncommitted at the time
  of writing): 570 tests, 9 skipped via `test/nif_guard.gleam` when `viva_burn.so`/`viva_llm.so`
  are absent. `sinuca*` tests were dropped (modules no longer exist). Reported soul-pool throughput: 3.14M soul-ticks/sec.
- Cleanup in progress: `arduino/`, legacy UI simulator, `scripts/`, `src/site/`
  deleted; game-specific modules in `src/viva/embodied/` removed.
- Experiments (2026-11-01, uncommitted): `VivaConfig.noise_sigma`/`seed` make the O-U noise
  term opt-in (default 0.0 keeps today's deterministic path); `gleam run -- ablation --souls N --ticks T --seed S`
  (`src/viva/infra/ablation.gleam`) compares supervisor+actors+resonance against the same souls run
  sequentially in one process. Result with 50 souls / 200 ticks: `IDENTICAL` (max_abs_diff 0.0) for
  sigma 0 and 0.05, and every soul saturates at pleasure=1.0, arousal=-1.0 by tick ~200 — investigate
  the drift (body→PAD delta vs. O-U reversion) before trusting any emergent-behaviour claim.
- Baseline 2026-11-01 (Gleam 1.17 / OTP 28, rebar3 3.28, no NIFs, no CUDA): `gleam build` ok,
  `gleam test` 6 passed (smoke suite), 13 pre-existing `src/` files fail `gleam format --check`. Full table in the
  workspace `AGENTS.md` table one directory up.
