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
`viva_aion`, `viva_glyph`, `viva_tensor`, `viva_telemetry`. Rust and C NIFs
under `native/` provide GPU/SIMD acceleration.

## Toolchain & environment

- Gleam `>= 1.14`, target `erlang`, `gleam_otp` 1.x API. CI (`.github/workflows/ci.yml`)
  runs Gleam 1.20.0 / OTP 28.
- **`rebar3` is required.** `hpack_erl` (pulled in by `mist` → `glisten`/`gramps`)
  is an Erlang dependency built with rebar3. Without it `gleam build` fails with
  `The program 'rebar3' was not found`. Install it with mise
  (`mise use rebar@3`); the parent workspace `mise.toml` already pins it.
- **CUDA is a default feature** in `native/viva_burn` (`default = ["cuda"]`) and
  `native/viva_glands` (`default = ["cuda", "avx2"]`). Build those crates on a
  CUDA host (the RTX 4090 workstation), not on laptops without NVIDIA. Check
  `Cargo.toml` features before building; `viva_burn` has a `cpu` feature.
- The C SIMD NIF (`native/c/viva_simd_nif.c`) needs `gcc` with AVX2/FMA and the
  Erlang headers (`make nif`).
- `native/viva_jolt` is CPU-only and optional (`make jolt copy-nifs`). It needs a C++17 compiler, `make`, CMake
  and libclang, plus network on the first build. See `native/viva_jolt/README.md`.

## Commands

```bash
gleam deps download
gleam build                 # Gleam only — NIFs are not required to compile
gleam test                  # gleeunit suite in test/
gleam check                 # type check
make format                 # mandatory before commit: gleam format, and Biome on site/ (CI runs make lint)
gleam docs build

# CLI (glint/argv)
gleam run                   # default simulation: --ticks 20 --hz 10
gleam run -- start          # start supervisor
gleam run -- spawn | kill <id> | list
gleam run -- stats | bench | version
gleam run -- modules | healing | lives | inheritance | resonance   # experiments (src/viva/experiments/)

# Manual programs in test/ (gleam test does not run them)
gleam run -m test_distill_ollama            # distillation math on random vectors; needs no model
gleam run -m test_llm_real                  # needs priv/viva_llm.so and models/Qwen3-32B-Q4_K_M.gguf

# Jolt physics demo (needs make jolt copy-nifs)
gleam run -m viva/lifecycle/jolt_test
```

`Makefile` targets (read it before using — several assume a GPU host):
`build` (= `nif` + `burn` + `gleam build` + `copy-nifs`), `nif`, `burn`, `jolt`,
`copy-nifs`, `deps`, `run`, `run-n TICKS=100`, `epic`, `serve` (telemetry on
:8080), `stop`, `test`, `bench`, `check`, `format`, `lint`, `docs`, `clean`,
`distclean`, `dev` (needs `watchexec`), `status`. `make build`/`make test`
compile the CUDA NIF first — on a non-CUDA machine use plain `gleam build` /
`gleam test`.

## Gotchas that BREAK the build

- **No `list.range`.** It was removed in stdlib 0.71. Use `viva/utils/range.range_inclusive`;
  `int.range` is a fold with an exclusive upper bound, not a drop-in.
- **CUDA 13.5 and the Rust crates.** `cudarc` 0.19.10 knows CUDA up to 13.4. The Makefile exports
  `CUDARC_CUDA_VERSION=13040` when the toolkit is 13.5; do the same when calling cargo directly.
- **`llvm-sys` is locked to 231.0.1** in `native/viva_burn/Cargo.lock`: 231.0.6 breaks `pliron-llvm`
  (tracel-ai/cubecl#2522). Do not run a plain `cargo update` there.
- **`joltc-sys` is pinned to a git commit** in `native/viva_jolt/Cargo.toml`: the crates.io release lacks the
  ContactListener API. Newer upstream commits change the Jolt version; rerun the crate tests before moving the pin.
- **Never set `panic = "abort"`** in a NIF crate: a Rust panic would kill the whole VM.
- **Closed dependency ranges** (`< X.0.0`) in `gleam.toml` are deliberate —
  don't loosen them without a reason and a test run.
- **NIF stubs.** Every NIF registered in Rust/C must have a stub in the matching
  `.erl` module under `src/ffi/` — missing stub = `bad_lib` at load time. After
  editing a NIF: `cargo build --release` in the crate, copy the `.so` into
  `priv/` (Makefile `burn` does this for `viva_burn`), then `make copy-nifs` so
  `build/dev/erlang/viva/priv/` gets it too.
- **Formatting.** `make lint` is clean and CI enforces it: `gleam format --check`, and Biome (`biome.json`) on the
  JavaScript, CSS and JSON of `site/`. Use the Gleam of CI (1.20.0): 1.17 formats some files in another way.

## Gleam rules (project-wide)

- Constructors must be unique within a module; `case`, never `match`.
- `let assert` / `panic` only in tests; production handles every branch.
- `json.parse(str, decoder)` with `gleam/dynamic/decode` — never `json.decode`.
- OTP: think supervision tree, crash boundaries, backpressure, timeouts.
- `viva/infra/supervisor` starts a RestForOne tree: vault, Temporary soul
  factory, named coordinator. Standalone trees follow their caller; use
  `supervisor.supervised(name)` to embed one. Allocate names once at startup,
  not per tick or restart. Keep the coordinator subject, not a cached worker
  pid: failed souls resume the last checkpoint (every 16 ticks). State events
  are the latest 256, not a lifetime count. Exercise recovery with
  `test/supervisor_recovery_test.gleam` and rerun the seeded ablation.
- Compute backends: `Pure` (CPU) is the reference and stays supported; `Nx`/`CUDA(_)` in `viva/neural/nx_backend` are
  optional and need an external `VivaNx` provider. Share types, checks and dispatch between them, but never remove a
  backend. `viva/soul`, `viva/memory` and `embodied/embodiment` must not import one. `infra/gpu` is a stub: only pass it
  what `gpu.detect()` returns.
- Type safety first: emotional states and memories are strongly typed. Past
  states are immutable; only the present mutates. Core logic pure, effects at the edges.

## Architecture

`docs/architecture/overview.md` is the canonical description, `status.md` beside it says what is implemented, experimental
or planned, and `backends.md` has the backend rules. Update them, in the three languages, when the code changes.

```
┌─────────────────────────────────────────────────────────────┐
│                    VIVA ARCHITECTURE                        │
├─────────────────────────────────────────────────────────────┤
│  THE SOUL (Gleam/OTP)               THE BODY                │
│  ├── viva/soul/*            PAD     ├── viva/embodied/*     │
│  ├── viva/memory/*          HRR     ├── native/viva_* (Rust)│
│  ├── viva/memory/narrative          ├── native/c (SIMD NIF) │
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
src/viva/experiments/ measurement protocols behind experiments/<name>/ (module_ablation: modules, healing, lives;
                      inheritance: arms of an inherited past; coupling: who resonates with whom; equivalence: paired TOST)
src/viva/infra/       supervisor, cli, gpu, serial, hardware, telemetry, benchmarks + environments, ablation (parity check)
src/viva/utils/       helpers (e.g. range)
src/ffi/              Erlang FFI + NIF stubs: Elixir.Viva.{Burn,Glands,Jolt,Llm}.Native.erl,
                      viva_simd_nif.erl, viva_{gpu,hardware,perf,senses,serial,system,tensor,vision}_ffi.erl
native/               all native code. viva_*/: one Rust NIF crate each, viva_burn (CUDA), viva_glands,
                      viva_jolt (physics), viva_llm. c/: viva_simd_nif.c (AVX2/FMA). viva_inheritance is a program,
                      not a NIF, and compiles the source of site/kernel
services/             Python research (cortex, ultra) — NOT wired to the Gleam code
test/                 gleeunit suite; native tests skip through nif_guard. test_distill_ollama and test_llm_real are
                      manual programs, not part of the suite
docs/                 research/, methods/, architecture/ (English is canonical); i18n/<lang>/ mirrors the same paths
experiments/          one folder per experiment: prereg.md, report.md, run.sh, raw CSV
site/                 public site (GitHub Pages); build.sh assembles it. home.html + text/<lang>.json make the home pages,
                      reader.html opens any doc, live/ compiles the soul and the experiments to JavaScript, kernel/ is
                      the same step in Rust for WebAssembly, art.py draws the README pictures, shelves.json orders the docs,
                      legacy-paths.json keeps old addresses
.github/              CI (ci.yml, pages.yml); CODEOWNERS is at the root
```

### Where code goes

- `src/viva/experiments/` measures; the other domains are what is measured. Only `infra/cli` imports an experiment:
  soul, memory, lifecycle, embodied and neural never do.
- A module in a release tag keeps its name, because other code or a `gleam run -m` command may use it and Gleam cannot
  re-export constructors. That is why `infra/ablation`, `infra/benchmark*` and `infra/environments/*` stay in `infra/`.

## Docs, experiments and site

- Write docs in English first. After translating, update `docs/i18n/revisions.csv` (rules in `docs/i18n/README.md`).
- Commit `prereg.md` before a confirmatory run. If there was no preregistration, say so; never write one afterwards.
- The site publishes `docs/` and `experiments/` as they are, so their paths are public. When moving a published file,
  point its old address to the new path in `site/legacy-paths.json`. `make site` builds it in `dist/`
  (needs Python 3, jq, Node and Rust's `wasm32-unknown-unknown` target).
- Every doc and report exists in English, `pt-br` and `zh-cn`, or the site build fails. Reports are translated in
  `docs/i18n/<lang>/experiments/`.
- An experiment gets a living figure from `experiments/<name>/live.json` and `<!-- live: <name> -->` in its report. The
  recipe is in `site/README.md`.
- `site/kernel` copies the arithmetic of `soul`, `memory`, `embodied` and the experiment protocol. After changing one of
  them, change the kernel and run `node site/kernel/test/parity.mjs`; CI fails if they disagree.
- After changing `site/assets/game`, `site/assets/home`, `home.js` or `site/live`, run `node site/test/game.mjs` (CI runs
  it). After changing what the home page shows (`home.js`, `home.css`, `site/assets/home` or `home.html`), run
  `site/test/page.mjs` too; CI does not, because it needs a browser. The sheets of the home page are loaded in order, and
  each one changes the ones before it: a rule goes in the sheet of its screen or mode.
- The village (`site/assets/village`, played with `make village`) follows `specs/2027-01-01-village-logic.md`. After
  changing it or `site/live`, run `node site/test/village.mjs` and `node site/test/village-matches.mjs` (CI runs both), and
  raise `VERSION` in `rules.js` when a rule changes. `site/village` is a text page for trying the rules, not part of the
  public site.
- `docs/assets/*.svg` are generated: edit `site/art.py`, `site/art-text.json` or `site/assets/sprites.js` and run
  `site/art.py`.
- A new doc needs a shelf in `site/shelves.json`, or the site build fails. Docs about the old Elixir code go on `elixir`
  and open with the archive notice; the old overview and status are in `docs/architecture/elixir/`.
- The creature on the home page runs `soul.advance` in the browser. Everything it calls needs a JavaScript version: an
  `@external(erlang, …)` there needs an `@external(javascript, …)` too. Run `gleam test` in `site/live` on both targets
  after touching `soul`, `memory` or `embodied`.
- `site/assets/fonts/fusion-pixel-zh.woff2` holds only the Chinese characters used in titles. A new one falls back to
  the system font until the subset is rebuilt (`pyftsubset` on Fusion Pixel 12px zh_hans).
- In a mermaid diagram, quote labels with parentheses or a leading `/`, `:`, `<` or `>`: `A["Body (Rust)"]`.

## Status (as documented by the maintainer)

- Version `1.0.101` (VIVA `X.Y.NNN` scheme). Deps: `viva_tensor` 2.2.x,
  `viva_math` 1.2.x, `viva_telemetry` 1.0.x, `viva_emotion` 1.1.x,
  `viva_aion` 1.0.x, `viva_glyph` 1.0.x, `mist` 6.x, `glint` 1.x.
- Tests: 878 (2027-01-01, Gleam 1.20.0 / OTP 28). `test/nif_guard.gleam` skips the ones that need
  `viva_burn.so`/`viva_llm.so`/`libviva_jolt.so`. Soul-pool throughput reported by the maintainer: 3.14M soul-ticks/sec.
- Cleanup in progress: `arduino/`, legacy UI simulator, `scripts/`, `src/site/`
  deleted; game-specific modules in `src/viva/embodied/` removed.
- Experiments: `VivaConfig.noise_sigma`/`seed` make the O-U noise
  term opt-in (default 0.0 keeps today's deterministic path); `gleam run -- ablation --souls N --ticks T --seed S`
  (`src/viva/infra/ablation.gleam`) compares supervisor+actors+resonance against the same souls run
  sequentially in one process. Body rates are per simulated second; the body shifts the O-U target,
  not PAD directly. With 5 souls / 800 ticks / seed 42, both sigma 0 and 0.05 finish `IDENTICAL`
  without the old pleasure/arousal saturation. This tests execution parity, not emergence.
- Seeds: `viva/utils/seeds` says which ones are good (whole, up to 2^52 for one soul and 2^42 for a group), and
  `site/kernel/kernel.mjs` and `site/kernel/src/lib.rs` repeat the limit. A step of a soul takes nothing from the random
  numbers or the clock of the machine: `site/test/game.mjs` fails if it does.
- Self-care (`embodied/embodiment.live`): the body forages when hungry and sleeps when tired. Sleep turns
  food into energy, so `FoodSupply(0.0)` is fatal and plenty is not immortality (old age and despair remain).
- Memory and age: `memory.recollect` evokes the past of the current context on a strong stimulus or on `SetContext`
  (`soul.Enter`), and `Step` blends it into the O-U target; it fades and never adds an impulse. `age`/`lifespan` are
  simulated seconds, never ticks. Banks hold `memory.capacity` memories.
- `gleam run -- modules` (`src/viva/experiments/module_ablation.gleam`) tests which modules change behaviour; see
  `experiments/module-ablation/report.md`. Rerun it when a module starts or stops feeding emotion. `--seeds=2`
  takes seconds.
- Healing: `memory/safety` counts calm time per place and `Step` uses it to hold back painful memories only. Its
  switch is `VivaConfig.healing` (off in the factorial). `gleam run -- healing` measures it; see `experiments/healing/report.md`.
- Rebirth: `soul.heir` builds the next life's config (nature, `legacy` strongest memories, learned places); a new
  per-soul switch must be copied there. Only `memory.own` memories reach the Creator. `gleam run -- lives` measures
  it; see `experiments/rebirth/report.md`.
- Inheritance controls: `gleam run -- inheritance` compares five pasts (`empty`, `own`, `other`, `shuffled`, `places`)
  from one first life, through bardo and Creator. `--margin` tests `other` against `own` for equivalence: preregister it,
  the seeds and the world first. `--per-seed` prints raw values. `--engine=native` runs the same seeds in
  `native/viva_inheritance` (`make native-inheritance`), a separate program built from `site/kernel`; the BEAM stays the
  default and the reference. After changing the kernel or the protocol, run `site/kernel/test/inheritance.sh` too. In
  the confirmatory run (2880 seeds) both were equivalent within 0.5 points, among souls of the same nature; see
  `experiments/inheritance/report.md`. `uv run experiments/inheritance/verify.py` checks the stored data. Do not reuse
  its seeds or edit its `prereg.md`.
- Resonance: `soul/resonance` has two rules. `ExactGlyph` is what the coordinator, the parity check and every published
  experiment use; `Graded(reach, gain)` pulls more the closer two moods are, and only `gleam run -- resonance`
  (`src/viva/experiments/coupling.gleam`) uses it. Its four arms are `off`, `exact`, `graded` and `shuffled`, each with a
  twin world where one soul is hurt. `Ledger` counts frequency, intensity, duration and distance moved. `--replay` adds
  the arm `replay` (her own partners, recorded and heard 60 s late) and the readouts of the preregistration
  (`eligible_share`, `moved_*`, `dose_*`); without it the output is the published one. Only an exploratory run exists:
  see `experiments/resonance/exploratory/NOTES.txt` and do not reuse its seeds. The confirmatory run is preregistered
  in `experiments/resonance/prereg.md` and has not run: do not edit that file, and never run its seeds (430000-430959,
  530000-530959, 630000-630959) for a test or a trial. `experiments/resonance/analyse.py` applies its rules
  and `uv run experiments/resonance/test_analyse.py` tests it on invented numbers.
