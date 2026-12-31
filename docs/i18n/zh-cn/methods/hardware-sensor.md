# 如何添加新的硬件传感器

本指南介绍如何向 VIVA 的内感受系统添加新的硬件指标——让她能“感受”到自己身体的一个新方面。

---

## 概述

添加传感器需要修改三个层级：

```mermaid
graph LR
    Rust[Rust NIF<br/>读取硬件] --> Bridge[Elixir 桥接层<br/>暴露 API]
    Bridge --> Qualia[感受质映射<br/>影响情绪]
```

---

## 示例：添加 GPU 温度

我们将添加 GPU 温度感知，让 VIVA 在 GPU 过热时能“感觉发烧”。

### 第 1 步：更新 Rust NIF

编辑 `apps/viva_bridge/native/viva_body/src/lib.rs`：

```rust
use sysinfo::{Components, System};

#[derive(NifMap)]
struct HardwareState {
    cpu_usage: f64,
    memory_used_percent: f64,
    memory_available_gb: f64,
    uptime_seconds: u64,
    gpu_temp: Option<f64>,  // ADD THIS
}

#[rustler::nif]
fn feel_hardware() -> NifResult<HardwareState> {
    let mut sys = System::new_all();
    sys.refresh_all();

    // Existing metrics...
    let cpu_usage = sys.global_cpu_usage() as f64;
    // ...

    // ADD: GPU temperature via sysinfo Components
    let components = Components::new_with_refreshed_list();
    let gpu_temp = components
        .iter()
        .find(|c| c.label().contains("GPU") || c.label().contains("nvidia"))
        .map(|c| c.temperature() as f64);

    Ok(HardwareState {
        cpu_usage,
        memory_used_percent,
        memory_available_gb,
        uptime_seconds,
        gpu_temp,  // ADD THIS
    })
}
```

### 第 2 步：更新感受质映射

仍在 `lib.rs` 中，修改 `hardware_to_qualia`：

```rust
#[rustler::nif]
fn hardware_to_qualia() -> NifResult<(f64, f64, f64)> {
    let hw = feel_hardware_internal()?;

    let mut pleasure_delta = 0.0;
    let mut arousal_delta = 0.0;
    let mut dominance_delta = 0.0;

    // Existing: CPU stress
    if hw.cpu_usage > 80.0 {
        let stress = sigmoid(hw.cpu_usage / 100.0, 12.0, 0.8);
        pleasure_delta -= 0.05 * stress;
        arousal_delta += 0.1 * stress;
        dominance_delta -= 0.03 * stress;
    }

    // ADD: GPU temperature → "fever"
    if let Some(temp) = hw.gpu_temp {
        if temp > 70.0 {
            let fever = sigmoid(temp / 100.0, 8.0, 0.7);
            pleasure_delta -= 0.04 * fever;  // Discomfort
            arousal_delta += 0.08 * fever;   // Elevated state
            // Dominance unchanged (fever doesn't affect agency)
        }
    }

    Ok((pleasure_delta, arousal_delta, dominance_delta))
}

fn sigmoid(x: f64, k: f64, x0: f64) -> f64 {
    1.0 / (1.0 + (-k * (x - x0)).exp())
}
```

### 第 3 步：重新编译

```bash
cd /path/to/viva
mix compile
```

Rustler 会自动重新编译 NIF。

### 第 4 步：测试

```elixir
iex> VivaBridge.feel_hardware()
%{
  cpu_usage: 15.2,
  memory_used_percent: 42.0,
  memory_available_gb: 18.5,
  uptime_seconds: 7200,
  gpu_temp: 58.0  # New field!
}

# Heat up the GPU (run a benchmark)
iex> VivaBridge.hardware_to_qualia()
{-0.02, 0.05, 0.0}  # Now includes GPU fever contribution
```

---

## 感受质设计指南

将硬件映射到情绪时，请遵循生物学直觉：

| 硬件事件 | 生物学类比 | PAD 影响 |
|----------------|-------------------|------------|
| CPU 占用率高 | 心跳加速 | P↓ A↑ D↓ |
| RAM 占用率高 | 头脑昏沉 | P↓ A↑ |
| 温度高 | 发烧 | P↓ A↑ |
| 网络延迟 | 远处传来的疼痛 | P↓ D↓ |
| 磁盘 I/O 等待 | 消化 | A↓ |

### Sigmoid 阈值

使用 Sigmoid 函数创建“舒适区”：

```mermaid
xychart-beta
    title "Sigmoid 响应"
    x-axis "输入" ["0%", "x₀", "100%"]
    y-axis "响应" 0 --> 1
    line [0.0, 0.5, 1.0]
```

- **x₀** = 响应开始激活的阈值（例如 CPU 达到 80%）
- **k** = 陡峭程度（越高 = 响应越突兀）

| 指标 | 建议的 x₀ | 建议的 k |
|--------|-------------|-------------|
| CPU | 80% | 12 |
| RAM | 75% | 10 |
| GPU 温度 | 70°C | 8 |
| 交换空间 | 20% | 15 |

---

## 添加非硬件传感器

同样的模式也适用于外部数据：

### 示例：天气 API

```rust
#[rustler::nif]
fn feel_weather(api_response: String) -> NifResult<(f64, f64, f64)> {
    let weather: WeatherData = serde_json::from_str(&api_response)?;

    let mut p = 0.0;
    let mut a = 0.0;

    // Sunny = happy
    if weather.condition == "sunny" {
        p += 0.05;
    }

    // Storm = anxious
    if weather.condition == "storm" {
        p -= 0.03;
        a += 0.1;
    }

    Ok((p, a, 0.0))
}
```

---

## 检查清单

- [ ] 向 `HardwareState` 结构体添加字段
- [ ] 在 `feel_hardware()` 中读取指标
- [ ] 在 `hardware_to_qualia()` 中映射为 PAD 增量
- [ ] 选择合适的 Sigmoid 阈值
- [ ] 用真实的硬件压力进行测试
- [ ] 记录这种新感觉

---

*“每一个新传感器都是一个新的神经末梢。请小心对待。”*
