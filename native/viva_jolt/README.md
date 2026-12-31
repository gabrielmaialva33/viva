# viva_jolt

Rust NIF that gives `viva/lifecycle/jolt` rigid bodies, raycasts, kinematic movement and contact events from
[Jolt Physics](https://github.com/jrouwe/JoltPhysics). It runs on the CPU and is optional: without it VIVA builds and
its Jolt tests skip.

## Build

From the repository root:

```bash
gleam build
make jolt copy-nifs                      # priv/native/libviva_jolt.so, then build/dev/erlang/viva/priv/
gleam run -m viva/lifecycle/jolt_test    # demo: fall, contact, raycast, kinematic move
gleam test                               # test/jolt_physics_test.gleam runs instead of skipping
(cd native/viva_jolt && cargo test --locked)
```

You need Rust, `git`, a C++17 compiler, `make`, CMake 3.16 or newer and libclang (for bindgen). On Ubuntu 24.04:
`apt install git g++ make cmake libclang-dev`. The first build downloads about 70 MB of sources. On x86-64, Jolt is
compiled for AVX2 and FMA, so the CPU must have them.

## Where Jolt comes from

| Layer | Source | Revision | License |
|---|---|---|---|
| `joltc-sys` | [SecondHalfGames/jolt-rust](https://github.com/SecondHalfGames/jolt-rust) | `ad50c8956bc7f1106ccb805dfa8a908bc1965e94` (2025-12-17) | MIT OR Apache-2.0 |
| JoltC | [SecondHalfGames/JoltC](https://github.com/SecondHalfGames/JoltC), submodule | `d8c12dccf289de35c88cd44b043886fc4e9464e9` | MIT OR Apache-2.0 |
| Jolt Physics | [jrouwe/JoltPhysics](https://github.com/jrouwe/JoltPhysics), submodule of JoltC | `0373ec0dd762e4bc2f6acdb08371ee84fa23c6db` (v5.3.0) | MIT |

All are compatible with VIVA's GPL-3.0-only; keep their notices when distributing the compiled library. The crate
still calls itself `0.3.1+Jolt-5.0.0`, but the submodule is Jolt 5.3.0.

The pin is a commit because `joltc-sys` 0.3.1, the latest release on crates.io (May 2024), has no ContactListener.
This crate used to depend on a local checkout of jolt-rust that was never committed. `ad50c89` was the upstream head
when the crate entered VIVA (2026-01-28), and the original `src/lib.rs` compiles against it unchanged.

To move the pin, change `rev` in `Cargo.toml`, run `cargo update -p joltc-sys`, run the commands above and update
this table.
