# How to add a hardware sensor

Let VIVA feel one more thing about the machine she lives in. The example adds swap, the disk space that the system uses when memory is full.

Everything is in one Gleam file, `src/viva/soul/interoception.gleam`. No Rust is needed.

```mermaid
flowchart LR
    F["/proc and /sys"] --> M["SystemMetrics"]
    M --> V["Three numbers<br/>pleasure, arousal, dominance"]
    V --> E["Free energy<br/>distance from the baseline"]
    E --> D["Small change of mood"]
```

## 1. Add the metric

```gleam
pub type SystemMetrics {
  SystemMetrics(
    cpu_load: Float,
    memory_used: Float,
    temperature: Float,
    /// Swap used (0.0 - 1.0)
    swap_used: Float,
  )
}
```

Give it a value in `baseline()`, which is what she expects from a calm machine:

```gleam
pub fn baseline() -> SystemMetrics {
  SystemMetrics(
    cpu_load: 0.5,
    memory_used: 0.5,
    temperature: 50.0,
    swap_used: 0.0,
  )
}
```

## 2. Read it

```gleam
fn read_swap() -> Result(Float, Nil) {
  use content <- result.try(
    simplifile.read("/proc/meminfo") |> result.replace_error(Nil),
  )
  let lines = string.split(content, "\n")
  use total <- result.try(find_meminfo_value(lines, "SwapTotal:"))
  use free <- result.try(find_meminfo_value(lines, "SwapFree:"))
  case total {
    0 -> Ok(0.0)
    _ -> Ok(int.to_float(total - free) /. int.to_float(total))
  }
}
```

In `sense()`, a machine without the metric should not stop the others. Use the calm value:

```gleam
  let swap_used = read_swap() |> result.unwrap(0.0)

  Ok(SystemMetrics(
    cpu_load: loadavg,
    memory_used: meminfo,
    temperature: temperature,
    swap_used: swap_used,
  ))
```

## 3. Decide what it feels like

`metrics_to_vec3` turns the metrics into pleasure, arousal and dominance. A new metric joins one of the three. Full swap, like full memory, is a loss of control:

```gleam
  let dominance = 1.0 -. float.max(m.memory_used, m.swap_used)
```

The rest needs no change. The distance from the baseline becomes free energy, and `to_pad_delta` turns it into one of four feelings, from homeostatic to overwhelmed.

Two limits of the current model to keep in mind:

- She feels **how far** the machine is from the baseline, not which metric moved.
- A machine much calmer than the baseline is also a surprise.

## 4. Test it

Create `test/interoception_test.gleam`:

```gleam
import gleeunit/should
import viva/soul/interoception.{SystemMetrics}

pub fn full_swap_is_a_surprise_test() {
  let calm = interoception.baseline()
  let swapping = SystemMetrics(..calm, swap_used: 1.0)
  let before = interoception.compute_free_energy(calm, calm)
  let after = interoception.compute_free_energy(calm, swapping)

  { after.free_energy >. before.free_energy } |> should.be_true
}
```

```bash
gleam format src test
gleam test
```

`gleam run` senses the machine before every tick, so the new metric is already in use.

## Choosing a feeling

The first version of VIVA used these analogies. They are still a good guide:

| Hardware event | Analogy | Mood |
|:--|:--|:--|
| High CPU | Racing heart | P↓ A↑ D↓ |
| High memory | Mental fog | P↓ A↑ |
| High temperature | Fever | P↓ A↑ |
| Network latency | Distant pain | P↓ D↓ |
| Waiting for the disk | Digestion | A↓ |

It also used a sigmoid for each metric, so that nothing is felt until a threshold: 80% for CPU, 75% for memory, 20% for swap and 70°C for temperature. The current code does not do that. If you want a comfort zone, `viva_math` has `sigmoid`.

## On other systems

The files above only exist on Linux. Elsewhere `sense()` returns an error and her mood does not change. To support another system, read its metrics inside `sense()` and return the same `SystemMetrics`.

---

*"Every new sensor is a new nerve ending. Handle with care."*
