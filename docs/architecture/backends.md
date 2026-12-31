# Compute backends

VIVA runs on the CPU, in Gleam. Nx/EXLA is an optional way to speed up the neural modules, and nothing in the repository depends on it.

Three rules hold everywhere:

1. **The Pure backend is supported.** It is the reference result, not a temporary fallback.
2. **Acceleration is opt-in.** VIVA must build, run and pass its tests without it.
3. **Backends may share logic, but none is removed for it.** Sharing code is fine; dropping `Pure`, `Nx` or `CUDA` to get there is not.

## The three choices

`viva/neural/nx_backend` defines them:

| Backend | Runs on | Status |
|:--|:--|:--|
| `Pure` | CPU, through `viva_tensor` | Implemented and tested |
| `Nx` | Whatever device the provider chose | The bridge is implemented; the provider is not included |
| `CUDA(gpu_index)` | Same path as `Nx` | Same as `Nx`. The index is not used yet |

`Pure` means without Nx. `viva_tensor` has a native library of its own, also optional, for large operations.

## Who uses them

| Uses a backend | Does not |
|:--|:--|
| `viva/neural/network_accelerated` | Souls, memory and body |
| `viva/neural/conv` | Supervisor and telemetry |
| | The experiments in `experiments/` |

So a GPU does not make a soul faster today.

## Choose a backend

```gleam
import gleam/io
import gleam/string
import viva/neural/nx_backend.{Nx, Pure}
import viva_tensor/tensor

pub fn main() {
  let assert Ok(a) = tensor.matrix(2, 2, [1.0, 2.0, 3.0, 4.0])

  // Always on the CPU.
  io.println(string.inspect(nx_backend.matmul(a, a, Pure)))

  // On Nx if a provider is loaded, on the CPU if not.
  io.println(string.inspect(nx_backend.matmul(a, a, Nx)))

  // What `Nx` really means right now.
  io.println(string.inspect(nx_backend.effective_backend(Nx)))
}
```

Without a provider, both products are equal and the last line is `Pure`.

`network_accelerated.forward` chooses by itself: Nx if it is loaded, Pure if not. `network_accelerated.forward_with_backend` and `conv.forward_with_backend` take the backend as an argument.

## Without a provider

This is the normal case. Every function of `nx_backend` still answers:

| Call | Result |
|:--|:--|
| Any operation with `Nx` or `CUDA(_)` | Same as `Pure` |
| `init()`, `cuda_available()` | `False` |
| `default_device()` | `"cpu"` |
| `set_backend("cuda")` | A warning in the log, and it stays on the CPU |
| `jit(f)`, `jit2(f)` | `f`, unchanged |
| `to_gpu(t)` | The tensor stays in memory |

`test/nx_backend_fallback_test.gleam` checks this for the three backends.

## Provide Nx

VIVA has no Elixir code, so the provider has to come from the application that uses VIVA. It is an Elixir module named `VivaNx`, on the code path together with Nx. EXLA is what makes it run on a GPU.

- It must export every function in `contract/0` of `src/ffi/viva_nx_check.erl`. If one is missing, the whole provider is refused and VIVA stays on the CPU.
- The check runs once and is cached. If the provider is loaded later, call `nx_backend.init()`.

The tests load a fake provider to prove that the bridge calls it. **No real Nx/EXLA provider is tested in this repository**, so there is no measured speed to quote, and two things are open:

- With a provider, the results can differ from `Pure` in the last digits.
- `Pure` returns an `Error` when shapes do not match. With a provider, that depends on the provider.

## Share logic between backends

Common logic can live in one place, as long as each backend still works alone.

| Good to share | Stays in each backend |
|:--|:--|
| Types, such as `Backend`, `Activation` and `Tensor` | The arithmetic itself |
| Checks of shapes, axes, padding and stride | Moving data between the CPU and the device |
| Splitting and joining batches | Compilation (`jit`) |
| The choice of backend: `effective_backend` | |
| Test cases and expected results | |

When you add or change an operation:

1. Write the `Pure` version first. It defines the right answer.
2. Add the `Nx | CUDA(_)` branch behind `effective_backend`.
3. If it calls a new provider function, add it to `contract/0` too.
4. Test the three backends in `test/nx_backend_fallback_test.gleam`.

The core stays out of this: `viva/soul`, `viva/memory` and `viva/embodied/embodiment` must not import a backend. The browser runs the same code.

## `viva/infra/gpu` is a stub

It has its own `CPU`, `GPU` and `ExlaCpu` types, for batches of moods. Its native side, `viva_gpu_ffi.erl`, does not compute anything:

- `gpu.detect()` always answers `CPU`, and that path works.
- Passing `GPU` or `ExlaCpu` by hand gives a wrong result: the mood batches come back unchanged, and the matrix functions give an empty list.

Always pass it what `gpu.detect()` returns.

## Other native code

These libraries are not Nx backends. Each one is optional and has its own API.

| Library | For | Needs | If it is missing |
|:--|:--|:--|:--|
| `native/c` | Fast vectors for `viva/memory/simd` | AVX2 and FMA | Same functions, in Erlang |
| `native/viva_burn` | Batches of networks and a 2D physics task | CUDA by default; has a `cpu` feature | Calls crash with `undef` |
| `native/viva_glands` | Holographic vectors | CUDA by default; CPU with `make glands-cpu` | Calls crash with `undef` |
| `native/viva_jolt` | 3D physics | CPU only | Calls crash with `undef` |
| `native/viva_llm` | Hidden states of a language model | A GGUF model | Calls crash with `undef` |

Tests that need `viva_burn`, `viva_jolt` or `viva_llm` skip themselves when it is absent. `site/kernel`, in Rust, is the soul's arithmetic for the public site, in WebAssembly. `native/viva_inheritance` builds the same source as a program for one experiment: `gleam run -- inheritance --engine=native` starts it after `make native-inheritance`. It is not a NIF, the BEAM is the default and the reference, and a missing program is an error.
