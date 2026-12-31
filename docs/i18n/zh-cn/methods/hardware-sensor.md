# 如何添加硬件传感器

让 VIVA 多感受一件关于她所在机器的事。本例添加的是交换空间（swap）：内存用满时系统使用的磁盘空间。

所有改动都在一个 Gleam 文件中：`src/viva/soul/interoception.gleam`。不需要 Rust。

```mermaid
flowchart LR
    F["/proc 和 /sys"] --> M["SystemMetrics"]
    M --> V["三个数字<br/>愉悦、唤醒、支配"]
    V --> E["自由能<br/>与基线的距离"]
    E --> D["心情的小幅变化"]
```

## 1. 添加指标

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

在 `baseline()` 中给它一个值，也就是她对一台平静机器的预期：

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

## 2. 读取指标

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

在 `sense()` 中，缺少该指标的机器不应影响其他指标。此时使用平静时的值：

```gleam
  let swap_used = read_swap() |> result.unwrap(0.0)

  Ok(SystemMetrics(
    cpu_load: loadavg,
    memory_used: meminfo,
    temperature: temperature,
    swap_used: swap_used,
  ))
```

## 3. 决定它带来什么感受

`metrics_to_vec3` 把各项指标转换为愉悦、唤醒和支配。新指标要归入三者之一。交换空间用满与内存用满一样，意味着失去控制：

```gleam
  let dominance = 1.0 -. float.max(m.memory_used, m.swap_used)
```

其余部分不需要改动。与基线的距离会变成自由能，`to_pad_delta` 再把它转换为四种感受之一，从稳态到不堪重负。

当前模型有两个限制需要记住：

- 她感受到的是机器偏离基线**有多远**，而不是哪个指标发生了变化。
- 比基线平静得多的机器同样会让她惊讶。

## 4. 测试

创建 `test/interoception_test.gleam`：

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

`gleam run` 在每个 tick 之前都会感受机器，因此新指标已经在使用了。

## 选择感受

VIVA 的第一个版本使用了以下类比。它们仍然是很好的参考：

| 硬件事件 | 类比 | 心情 |
|:--|:--|:--|
| CPU 占用高 | 心跳加速 | P↓ A↑ D↓ |
| 内存占用高 | 头脑昏沉 | P↓ A↑ |
| 温度高 | 发烧 | P↓ A↑ |
| 网络延迟 | 远处传来的疼痛 | P↓ D↓ |
| 等待磁盘 | 消化 | A↓ |

那个版本还为每个指标使用了 Sigmoid，在达到阈值之前不会有任何感受：CPU 80%，内存 75%，交换空间 20%，温度 70°C。现在的代码没有这样做。如果你想要一个舒适区，`viva_math` 提供了 `sigmoid`。

## 其他系统

上述文件只存在于 Linux。在其他系统上，`sense()` 会返回错误，她的心情不会改变。要支持其他系统，请在 `sense()` 中读取该系统的指标，并返回同样的 `SystemMetrics`。

---

*“每一个新传感器都是一个新的神经末梢。请小心对待。”*
