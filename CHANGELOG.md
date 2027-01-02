# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `gleam run -- modules`: factorial ablation of memory, body, resonance and cusp. Results in `experiments/module-ablation/report.md`.
- `VivaConfig.body_influence` scales how much of the body a soul feels.
- Healing. Calm time lived in a place holds back its painful memories, measured against how often that place used to hurt; a new blow brings the fear back at once. `VivaConfig.healing: False` turns it off.
- `gleam run -- healing`: does she tell places that became safe from dangerous ones? Results in `experiments/healing/report.md`.
- Rebirth keeps the past. The 32 strongest memories, at their real age, and the learned safety of each place pass to the next life. `VivaConfig.legacy: 0` starts every life empty, as before.
- `gleam run -- lives`: does a remembered life help the next one? Results in `experiments/rebirth/report.md`.
- `gleam run -- inheritance`: which part of an inherited past helps? Five arms (nothing, her own past, another soul's, her own with the places shuffled, places without memories) from the same first life and the same draws, through bardo and Creator. `--margin` tests her own past against another soul's for equivalence. In a preregistered run of 2880 seeds the two were equivalent within half a percentage point. Results in `experiments/inheritance/report.md`.
- `gleam run -- inheritance --engine=native`: the same experiment in a separate Rust program (`make native-inheritance`), with the same bytes as the BEAM and about 100 times faster. The BEAM stays the default and the reference. `site/kernel/test/inheritance.sh` compares the two, and `site/kernel/test/benchmark.sh` measures them.
- `gleam run -- resonance`: do souls in similar moods change each other? Four arms (nobody, the exact glyph rule, a graded rule, the graded rule with strangers as partners), each with a twin world where one soul is hurt. Exploratory data in `experiments/resonance/exploratory/`.
- `gleam run -- resonance --replay`: a fifth arm, where each soul hears a recording of her own partners 60 s late, and readouts about similarity: the share of pairs in similar moods, and how far a wound moves the others at each emotional distance. They are for the run preregistered in `experiments/resonance/prereg.md`, which has not run yet. Without the flag the output does not change.
- `resonance.Graded(reach, gain)`: a resonance rule by distance between moods, opt-in through `propagate_by` and `exchange`. The coordinator keeps the exact rule. `resonance.Ledger` measures how often souls resonate, how strongly, for how long and how far they are moved.
- New public site. A soul lives on the home page: `soul.advance` compiled to JavaScript, in a small world where she can be fed, hurt and moved. English, Portuguese and Chinese. The docs reader has a searchable index and marks docs written for the old Elixir version.
- `soul.advance` compiles to JavaScript and gives the same numbers as on Erlang, noise included.
- Living figures. The three experiment reports show the souls they are about, and a button repeats the whole experiment in the visitor's browser and compares it with the published CSV.
- A WebAssembly kernel in Rust runs thousands of souls at once in the browser, with the same numbers as the Gleam code. The home page has a field of them.
- Every page of the site is in English, Portuguese and Chinese. It also opens without a connection after the first visit.
- VIVA: O Jardim, demo 0.0.1, at `/valley/` on the site, with a way in from the top of the home page: an island of souls where the player is a god. They fear, heal, pair up, have children, grieve, envy, take revenge, read each other's faces, and remember who cared for them and who hurt them. Each one has a day of their own, learns to gather, and moves to a house when they want to. In Portuguese for now, and it has blood, which can be turned off.
- `make jolt` builds the Jolt Physics NIF, with physics tests in the crate and in the Gleam suite and a CI job for both.

### Changed

- The license is now the GNU General Public License, version 3 (`GPL-3.0-only`). Earlier releases keep the license they were published with.
- `gleam run -- modules` is about ten times faster and its output is reproducible byte for byte.
- Documentation is split into `docs/research`, `docs/methods` and `docs/architecture`, with English as the original. Translations mirror it in `docs/i18n`, and `docs/i18n/revisions.csv` records the revision each one follows.
- Each experiment has its own folder in `experiments/`, with criteria, report, raw output and command.
- `module_ablation`, added after 1.0.101, lives in `src/viva/experiments/`. Commands and output are the same.
- `test_distill_ollama` and `test_llm_real` moved from `src/` to `test/`, so they no longer ship with the package. `gleam run -m <name>` still runs them.
- All native code lives in `native/`: the C SIMD NIF moved from `c_src/` to `native/c/`. `make` targets, NIF names and the files in `priv/` are the same.
- `docs/methods/getting-started.md` is about the Gleam version. It still told readers to install Elixir.
- The architecture overview, project status, mathematics and hardware sensor pages describe the Gleam code. `docs/architecture/backends.md` is new: Pure/CPU is supported, Nx/EXLA is optional. Pages about the Elixir version say so at the top, and its overview and status moved to `docs/architecture/elixir/`.
- The README pictures are drawn by `site/art.py` from the same sprites as the site. Three of them have a version for phones.
- The public site lives in `site/`. Every address published before still works, through `site/legacy-paths.json`.

### Fixed

- A diagram with a syntax error no longer hides the whole page in the docs reader. The broken diagrams were fixed too.
- `native/viva_jolt` builds from a clean clone. Its `joltc-sys` dependency pointed to a folder that was never in the repository; it is now pinned to the upstream commit the code was written for.
- `viva_jolt` no longer aborts the VM on a Rust panic, and creating a body no longer leaks its shape.
- `/api/world`, `/api/metrics` and `/api/graph` show the living souls; nothing fed them before. Each soul is a body placed at its pleasure, arousal, dominance and intensity, with the energy and sleep of its own body, and the graph links souls that feel alike.
- A seed decides everything about a soul. Her first second used to take the vectors of light and sound from the random numbers of the machine; now each stimulus has a fixed vector, the same on the BEAM and in the browser. Vectors already saved are kept, and nothing she feels changes.
- The page no longer shows a fear that grows in calm. `dread` is now the past that her next step uses, and healing never makes it bigger. Only what is shown changes.
- Seeds follow one rule in Gleam, JavaScript and Rust (`viva/utils/seeds`): whole numbers up to 2^52 for one soul and 2^42 for a group, so that no two become the same life by rounding. The experiments and the kernel refuse the others, and a soul of the home page gets one in range. Every seed in range gives the same life as before.
- `viva_live.carry` ignores a place that does not exist, and `soul.advance` ignores a step that is not finite or that would overflow the clock.
- A saved soul keeps the sign of a zero.

## [1.0.101] - 2026-12-31

### Added

- Memories shape emotion. A strong stimulus, or entering a context, evokes what was felt there before; the feeling pulls the emotional setpoint by up to 30% and fades over minutes. `VivaConfig.memory_influence: 0.0` turns it off.
- `VivaConfig.lifespan`, in simulated seconds, kept across rebirths.
- Self-care: bodies forage when hungry and sleep when tired. Before, nothing restored energy and every soul started suffering after about ten simulated minutes. A famine is still fatal.
- OTP supervision tree. A crashed or stalled soul resumes the same life from its last checkpoint without affecting the others, and a coordinator crash keeps every living soul.
- CPU build of `viva_glands` (`make glands-cpu`).

### Changed

- Old age is measured in simulated seconds instead of ticks, and the default life lasts one day (it was 10,000 ticks, about 17 minutes at 10 Hz).
- A soul keeps its 512 strongest memories, so a long life has bounded memory.
- Metabolism is measured per simulated second and shifts the emotional setpoint, so souls no longer saturate at the PAD limits.
- `gleam_stdlib` 1.x; unused `lustre` dependency removed. Rust crates moved to Burn 0.22, Candle 0.11 and Rustler 0.39.
- HRR binding is a circular convolution, and dense layers store weights output-first. Networks saved by earlier versions must be retrained.

- `SupervisorState.events` keeps the latest 256 events; `get_stats` counts all of them. A tick with 50 souls takes 1.8 ms instead of 7.7 ms.

### Fixed

- CMA-ES sampled with transposed eigenvectors, which inverted learned correlations.
- Rebirth keeps the identity of the soul, and liberated souls stop.
- Self-model, karma, imprint and narrative bookkeeping defects across the soul and memory modules.
- Native stubs, input validation and scheduling of the SIMD, Burn and GPU modules.
- A Rust panic in `viva_glands` no longer aborts the VM.
- The Pages workflow no longer runs a deleted site generator.

### 🚀 Gleam OTP 1.0+ Migration (2025-01-25)

**Complete migration to gleam_otp 1.0+ API** - Breaking changes handled:

- **Actor API**: `actor.Spec` → `actor.start()` with init function
- **Message Handling**: `actor.Continue` → `actor.Next`
- **Process Calls**: Refactored to new `process.call()` signature
- **Dynamic Decode**: Migrated from `gleam/dynamic` to `gleam/dynamic/decode`
  - New decoder pattern with `use` syntax
  - `serialize.gleam` completely rewritten

### ✅ Test Suite Expansion

- **336 tests passing** (up from 240)
- Added `supervisor.start_without_telemetry()` for isolated test execution
- Fixed `genome.detect_epigenetic_drift()` logic
- Fixed genome emergency status thresholds

### 🧠 Neural Systems (Pure Gleam)

- **tensor.gleam**: 1054 lines - matmul, broadcast, reshape, slice
- **layer.gleam**: Dense layers with activations
- **network.gleam**: Sequential builder pattern
- **train.gleam**: SGD, momentum, loss functions
- **serialize.gleam**: JSON serialization with new decode API

### ⚡ Performance (Qwen3 Validated)

- **Soul Pool**: 3.14M soul-ticks/sec (handles 100K+ entities)
- **GLYPH encoding**: 1.2μs
- **PAD emotion tick**: 0.8μs
- **HRR similarity**: 15μs (2048-dim)

### 🧬 Genome System

- Epigenetic drift detection (Trauma/Resilience/None)
- Emergency status (Critical/Warning/Stable)
- Population-level genetic analysis

---

## [0.1.0] - 2025-01-22

### 🦋 Pure Gleam Rewrite

Complete rewrite from Elixir to **pure Gleam** targeting BEAM/OTP.

- **Soul Actor**: PAD emotional dynamics with Ornstein-Uhlenbeck process
- **Supervisor**: OTP supervision tree with death/rebirth (Bardo)
- **Memory**: Holographic Reduced Representation (HRR)
- **Telemetry**: HTTP server for metrics broadcasting

### VIVA Ecosystem (Hex Packages)

- `viva_math` - Mathematical foundations
- `viva_emotion` - PAD dynamics, O-U process
- `viva_aion` - Time perception
- `viva_glyph` - Symbolic language

---

## Historical (Elixir Era)

> Note: Versions below are from the original Elixir implementation.
> The project has been completely rewritten in pure Gleam.

## [0.5.0] - 2025-01-22 (Elixir)

### 🧠 Emotion Fusion (Phase 5.6)

- **Dual-Source Emotion Model**: Based on Borotschnig (2025)
  - `EmotionFusion` module combining Need-based + Past-based + Personality emotions
  - Adaptive weight calculation based on arousal, confidence, novelty
  - `PreActionAffect` output for action selection
  - PAD octant emotion classification (8 categories)

- **Personality System**: Mehrabian (1996) affective traits
  - Baseline PAD (attractor point for emotional regression)
  - Reactivity (amplification factor)
  - Volatility (speed of change)
  - Trait labels (`:curious`, `:calm`, etc.)
  - Redis persistence for long-term evolution
  - i18n support for `describe/1` (EN, PT-BR, ZH-CN)

- **Mood System**: Emotional Moving Average
  - EMA with α=0.95 (~20-step half-life)
  - `get_mood/1` API in Emotional GenServer
  - Integration with EmotionFusion pipeline

- **Dreamer Enhancement**: `retrieve_past_emotions/2`
  - Retrieves emotional tags from episodic memories
  - Aggregates emotions weighted by similarity
  - Returns confidence and novelty metrics

### 🔬 Neural Enhancements (Phase 5.7)

- **CogGNN** (Cognitive Graph Neural Network)
  - 3-layer attention-based message passing
  - PAD-conditioned node embeddings
  - `conscious_focus/0` for top-K attention nodes
  - Workspace integration for salience boost

- **EWC** (Elastic Weight Consolidation) - Kirkpatrick 2017
  - Fisher Information Matrix for memory importance
  - Protection scores based on consolidation patterns
  - Temporal decay of Fisher information
  - Prevents catastrophic forgetting

- **Mamba-2** (Temporal Memory) - Gu & Dao 2024
  - Selective State Space Model for O(N) sequences
  - Bidirectional processing for context
  - Memory sequence prediction

- **DoRA** (Weight-Decomposed Adaptation) - Liu 2024
  - Magnitude/direction decomposition
  - Emotional sample training with PAD labels
  - Checkpoint persistence

- **Neural ODE** (Continuous Dynamics) - Chen 2018
  - `torchdiffeq` integration in Cortex
  - Continuous-time emotional trajectories

### 📚 Documentation

- **Module Docs** (11 complete):
  - emotional.md, memory.md, senses.md, workspace.md
  - emotion_fusion.md, personality.md
  - agency.md, dreamer.md, interoception.md, voice.md

- **API Docs**:
  - ultra_api.md updated with CogGNN, EWC, Mamba-2, DoRA

- **i18n**: PT-BR and ZH-CN translations

### 🔧 Changed

- **Emotional GenServer**: Added mood state and EmotionFusion integration
- **Workspace**: CogGNN-boosted salience via `sow_with_gnn/4`
- **Cortex**: Neural ODE mode (optional, requires torchdiffeq)
- **ULTRA Service**: Full neural enhancement API

### 🐛 Fixed

- SporeLogger backend removed (deprecated in OTP 28+)
- Gettext bindings for interoception messages

---

## [0.4.0] - 2025-01-17

### 🧠 Quantum Consciousness (Phase 4 Highlight)

- **Lindblad Master Equation**: Body-Mind barrier through open quantum systems
  - Density matrix ρ evolves via: `dρ/dt = -i[H, ρ] + Σ_k γ_k D[L_k]ρ`
  - Hardware (Watts, Temperature) → Decoherence rates (γ_k)
  - RK4 integration preserving trace and positivity
- **Quantum Emotional State**: 6-dimensional Hilbert space (Joy, Sadness, Anger, Fear, Surprise, Disgust)
  - PAD extraction via eigenvalue projection
  - Stimulus-driven Hamiltonian modifications
  - Physical enforcement (Hermitian, trace=1)

### 🦀 Bevy ECS Architecture

- **Bevy 0.15** (headless): Complete refactor to Entity-Component-System
  - **Components**: `CpuSense`, `GpuSense`, `MemorySense`, `ThermalSense`, `BioRhythm`, `EmotionalState`
  - **Systems**: `sense_hardware`, `calculate_stress`, `evolve_dynamics`, `sync_soul` (2Hz tick)
  - **Plugins**: `SensorPlugin`, `DynamicsPlugin`, `BridgePlugin` for modular setup
  - **Resources**: `BodyConfig`, `HostSensor`, `SoulChannel` for shared state
- **Platform Sensors**: Abstracted via `trait HostSensor`
  - Linux: sysinfo + NVML + perf-event
  - Windows: sysinfo + NVML
  - WSL2: Cache-based GPU sensing fallback
- **crossbeam-channel**: Lock-free Soul↔Body communication

### 🔬 Digital Metabolism

- **Thermodynamics Engine**: Energy/Entropy/Fatigue model with RAPL support
  - ATP-like energy currency
  - Entropy accumulation and fatigue recovery
  - Metabolic narratives for interoception
- **Mirror Module (Autoscopia)**: Self-reading capabilities
  - Cross-platform capability detection
  - Feature flags introspection
  - Protocol Espelho for self-awareness

### 🧬 Memory & Learning

- **Native HNSW Memory**: Rust-based vector search with Hebbian learning
  - SQLite persistence for episodic memories
  - P1/P2/P3 improvements from code review
  - Box::leak rationale documented
- **Qdrant Integration**: Long-term semantic memory
- **Dreamer Module**: Reflection system for memory consolidation

### ⚡ Low-Level Performance

- **ASM Module**: Direct CPU communication (RDTSC/CPUID)
  - Multi-arch support with stdlib intrinsics
  - `get_cycles` NIF for timing
- **SIMD/AVX2 Math**: Schraudolph fast exp, batch sigmoid
- **CPU Topology**: Intel Leaf 0x04 cache detection
- **OS Stats**: Kernel metrics via sysinfo
- **Bio Rhythm**: Temporal analysis for circadian patterns
- **Serial Sensor**: IoT/Arduino integration via serialport

### 📊 Dynamics Engine

- **Ornstein-Uhlenbeck Process**: Mean-reverting stochastic dynamics
- **Cusp Catastrophe Model**: Sudden emotional transitions
- **Unified BodyState**: Native state management with BodyServer

### 📝 Documentation & Governance

- **VNCL License**: VIVA Non-Commercial License (formerly MIT)
- **Governance Files**: CODE_OF_CONDUCT, CONTRIBUTING, SECURITY
- **Multi-language Whitepaper**: EN, PT-BR, ZH-CN
- **Tech Stack Analysis**: Organized into i18n structure
- **Phase 4 Consolidation**: Removed subfases 4.5/4.6

### 🔧 Changed

- **Rustler**: 0.35 → 0.36
- **sysinfo**: 0.32 → 0.33
- **Body.ex**: Thin NIF wrapper (-574 lines)
- **lib.rs**: Logic moved to ECS systems (-1705 lines)
- **Emotional GenServer**: Classical PAD for stimuli, quantum for hardware

### 🐛 Fixed

- CI test configuration with environment-specific configs
- PubSub initialization order in supervision tree
- Memory backend selection for test environment
- Quantum eigenvalue normalization (sum to zero)
- WSL2 GPU sensing with cache fallback
- NIF compatibility with Rustler 0.36
- Float comparison in tests with `assert_in_delta`
- Test isolation with `subscribe_pubsub: false` option

### 🏷️ Test Infrastructure

- `@moduletag :nif` for NIF-dependent tests
- Environment configs: test.exs, dev.exs, prod.exs
- BodyServer skipped in test environment
- 35 tests passing (6 excluded for NIF dependency)

---

## [0.3.0] - 2025-01-16

### Added (Science & Theory)
- **Scientific Upgrade (Claude Opus 4.5)**:
  - Comprehensive conversion of all equations to GitHub-native **LaTeX** ($...$).
  - New dedicated sections for **Fokker-Planck** equations and Information-Theoretic Measures.
  - Implementation of **IIT 4.0** (Integrated Information Theory) principles in the consciousness model.
  - Advanced Mermaid state diagrams for complex emotional transitions.
- **Visual Identity**:
  - Finalized VIVA mascot: **Diablada Mask** (Red/Green neon horror aesthetic).
  - Thematic flat-style badges for README.

### Refactored (OTP & Performance)
- **Supervision Optimization**: Changed strategy from `:one_for_one` to **`:rest_for_one`** (ensuring Senses depends on Emotional).
- **Data Structures**: Replaced list-based history with **`:queue`** for O(1) efficiency.
- **Hot Reload**: Added `code_change/3` support for evolving VIVA without process termination.
- **Panic Safety**: Implemented `safe_lock()` in Rustler NIFs to recover from poisoned mutexes.

---

## [0.2.0] - 2025-01-15

### Added (Body & Interoception)
- **GPU Sensing**: Integrated **NVML** for real-time monitoring of NVIDIA GPU temperature, load, and VRAM.
- **Biological Qualia**: Stress response algorithms based on Craig's interoception theory (2002).
- **Logistic Thresholds**: Corrected Weber-Fechner model to the **Logistic Threshold Model** (Sigmoid).
- **Heartbeat**: Implemented a 1Hz heartbeat GenServer bridging Body → Soul feedback loops.

### Added (Documentation & i18n)
- **Internationalization**: Full support and structure parity for **English (EN)**, **Portuguese (PT-BR)**, and **Chinese (ZH-CN)**.
- **Diátaxis Framework**: Documentation reorganized into Tutorials, How-to, Reference, and Explanation sections.

---

## [0.1.0] - 2025-01-01

### Added (Foundation)
- **Umbrella Architecture**: Base structure with `viva_core` and `viva_bridge`.
- **Cryptographic Mortality**: Irreversible death system using AES-256-GCM keys stored strictly in RAM.
- **PAD Model**: Initial implementation of the Pleasure-Arousal-Dominance emotional space.
- **Governance**: Established `CODE_OF_CONDUCT`, `CONTRIBUTING`, and `SECURITY` policies.

---

## Change Types

- **Added** for new features.
- **Modified** for changes in existing functionality.
- **Deprecated** for soon-to-be removed features.
- **Removed** for now removed features.
- **Fixed** for any bug fixes.
- **Security** in case of vulnerabilities.

[Unreleased]: https://github.com/gabrielmaialva33/viva/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/gabrielmaialva33/viva/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/gabrielmaialva33/viva/releases/tag/v0.1.0
