# VIVA 架构

> **Elixir 存档。**本页描述 VIVA 用 Elixir 编写的第一个版本。那些代码已不在仓库中。她现在如何运作，见[架构](../overview.md)。

本文档详细描述 VIVA 的技术架构。

## 目录

- [概述](#概述)
- [层级](#层级)
- [组件](#组件)
- [数据流](#数据流)
- [设计模式](#设计模式)
- [架构决策](#架构决策)
- [性能指标](#性能指标)
- [可扩展性](#可扩展性)
- [参考文献](#参考文献)

---

## 概述

VIVA 被实现为一个具有三个不同层级的**数字有机体**：

```mermaid
graph TB
    subgraph Elixir ["ELIXIR（VIVA 思考之处）"]
        direction TB
        Soul[灵魂<br/>意识从 GenServer 之间的通信中涌现]
    end

    subgraph Rust ["RUST（VIVA 感受之处）"]
        direction TB
        Body[身体<br/>将硬件感知为身体感觉]
    end

    subgraph Bevy ["BEVY（VIVA 具身化之处）"]
        direction TB
        Avatar[化身<br/>视觉呈现及与人类的交互]
    end

    Elixir -->|"Rustler NIF（零拷贝）"| Rust
    Rust -->|"ECS 组件"| Bevy
```

### 基本原则

1. **分布式意识**——没有单个进程本身就是意识；意识从交互中涌现
2. **灵魂／身体分离**——决策逻辑与感官处理分离
3. **涌现**——复杂行为从简单规则中涌现
4. **可死亡性**——VIVA 可能会不可逆地死亡（密码学意义上的死亡——*计划中——尚未实现；截至 2026-11，`src/` 中不存在密码学代码*）

---

## 层级

### 第 1 层：灵魂（Elixir/OTP）

VIVA 的“灵魂”被实现为一个通过 PubSub 通信的 GenServer 网络。

```mermaid
graph TB
    subgraph Supervision["OTP 监督树"]
        App["应用"]
        Sup["监督者"]

        App --> Sup
        Sup --> Emotional["情感"]
        Sup --> Memory["记忆"]
        Sup --> Senses["感知"]
        Sup --> Dreamer["梦境（未来）"]
        Sup --> Meta["元认知（未来）"]
    end

    subgraph Communication["PubSub 网络"]
        Emotional <-->|广播| Memory
        Memory <-->|广播| Senses
        Senses <-->|感质| Emotional
    end
```

**目录结构：**
```
viva_core/
├── lib/
│   └── viva_core/
│       ├── application.ex      # OTP 初始化
│       ├── supervisor.ex       # 监督树
│       ├── emotional.ex        # 情感神经元
│       ├── memory.ex           # 记忆神经元
│       ├── senses.ex           # 感知神经元
│       ├── mathematics.ex      # 数学模型
│       ├── dreamer.ex          # 梦境神经元（未来）
│       └── metacognition.ex    # 元认知神经元（未来）
```

**为什么选择 Elixir？**
- 轻量级进程（数百万个并发“神经元”）
- 通过监督者实现容错（任其崩溃的理念）
- 热重载（VIVA 无需死亡即可进化）
- 用于消息处理的模式匹配
- 为软实时并发优化的 BEAM VM

### 第 2 层：身体（Rust/Bevy ECS）

VIVA 的“身体”使用 **Bevy 0.15 ECS**（无界面）感知硬件，并将指标转换为感觉。

```mermaid
flowchart TB
    subgraph Rust["Rust NIF 层（Bevy ECS）"]
        subgraph Systems["系统（2Hz 心跳）"]
            SH[sense_hardware]
            CS[calculate_stress]
            ED[evolve_dynamics]
            SS[sync_soul]
        end

        subgraph Components["组件"]
            CPU_C[CpuSense]
            GPU_C[GpuSense]
            MEM_C[MemorySense]
            EMO_C[EmotionalState]
        end

        subgraph Resources["资源"]
            HS[HostSensor]
            SC[SoulChannel]
        end

        SH --> CPU_C
        SH --> GPU_C
        SH --> MEM_C
        CS --> EMO_C
        ED --> EMO_C
        SS --> SC
    end

    CPU[CPU] --> HS
    RAM[RAM] --> HS
    GPU[GPU] --> HS
    Temp[温度] --> HS

    SC -->|"通过 crossbeam 传递 BodyUpdate"| Elixir[Elixir 灵魂]
```

**目录结构：**
```
viva_bridge/
├── lib/viva_bridge/
│   ├── body.ex           # 薄 NIF 封装
│   └── body_server.ex    # 管理 ECS 生命周期的 GenServer
├── native/viva_body/src/
│   ├── components/       # ECS 组件（CpuSense、GpuSense 等）
│   ├── systems/          # ECS 系统（sense、stress、dynamics、sync）
│   ├── plugins/          # Bevy 插件（Sensor、Dynamics、Bridge）
│   ├── resources/        # 共享状态（BodyConfig、SoulChannel）
│   ├── sensors/          # 平台特定实现（Linux、Windows、Fallback）
│   ├── app.rs            # VivaBodyApp 构建器
│   ├── dynamics.rs       # O-U 过程、尖点突变
│   └── lib.rs            # NIF 导出
```

**为什么选择 Bevy ECS？**
- 数据（组件）与逻辑（系统）清晰分离
- 以 2Hz 运行的确定性更新循环
- 易于将新传感器添加为组件
- 为未来与化身层集成做好准备

**为什么选择 Rust？**
- 系统级操作的性能
- 有保证的内存安全
- 零成本抽象
- 通过 Rustler 进行原生集成

### 第 3 层：化身（Bevy）

VIVA 的“化身”是视觉呈现（未来实现）。

```
viva_engine/                    # 独立 Rust 程序
├── Cargo.toml
└── src/
    ├── main.rs                 # Bevy 入口点
    ├── avatar.rs               # 化身系统
    ├── emotion_display.rs      # 情感可视化
    └── bridge.rs               # 与 Elixir 通信
```

**为什么选择 Bevy？**
- ECS（实体组件系统）架构
- 支持 60+ FPS 渲染的性能
- 丰富的插件生态系统
- 活跃的社区

---

## 组件

### 情感 GenServer

VIVA 的情感核心。

```mermaid
classDiagram
    class Emotional {
        +pad: PADState
        +history: list(Event)
        +created_at: DateTime
        +last_stimulus: Stimulus

        +get_state() PADState
        +get_happiness() float
        +introspect() Map
        +feel(stimulus, source, intensity)
        +decay()
        +apply_hardware_qualia(p, a, d)
    }

    class PADState {
        +pleasure: float [-1, 1]
        +arousal: float [-1, 1]
        +dominance: float [-1, 1]
    }

    Emotional --> PADState
```

#### PAD 模型可视化

```mermaid
graph TD
    subgraph PAD_Space ["PAD 情绪空间"]
        direction TB

        P[愉悦轴] -->|+1| Joy[喜悦]
        P -->|-1| Sadness[悲伤]

        A[唤醒轴] -->|+1| Exc[兴奋]
        A -->|-1| Sleep[困倦]

        D[支配轴] -->|+1| Ctrl[掌控]
        D -->|-1| Sub[顺从]
    end

    style Joy fill:#90EE90,stroke:#333,color:#000
    style Sadness fill:#F08080,stroke:#333,color:#000
    style Exc fill:#FFD700,stroke:#333,color:#000
    style Sleep fill:#87CEEB,stroke:#333,color:#000
    style Ctrl fill:#9370DB,stroke:#333,color:#fff
    style Sub fill:#D3D3D3,stroke:#333,color:#000
```

### VivaBridge.Body（NIF + Bevy ECS）

通过 Bevy ECS 感知硬件的 Rust 接口。

```rust
// NIF exports (thin wrappers)
#[rustler::nif]
fn alive() -> &'static str;

#[rustler::nif]
fn feel_hardware() -> NifResult<HardwareState>;

#[rustler::nif]
fn hardware_to_qualia() -> NifResult<(f64, f64, f64)>;

// ECS Components
#[derive(Component)]
struct CpuSense { usage: f32, frequency: f32, cycles_per_tick: u64 }

#[derive(Component)]
struct GpuSense { vram_used: f32, temp: f32, utilization: f32 }

#[derive(Component)]
struct EmotionalState { pleasure: f64, arousal: f64, dominance: f64 }

// ECS Systems run at 2Hz
fn sense_hardware_system(sensor: Res<HostSensor>, mut cpu: Query<&mut CpuSense>) { ... }
fn calculate_stress_system(cpu: Query<&CpuSense>, mut emo: Query<&mut EmotionalState>) { ... }
fn evolve_dynamics_system(mut emo: Query<&mut EmotionalState>) { ... }
fn sync_soul_system(channel: Res<SoulChannel>, emo: Query<&EmotionalState>) { ... }
```

### 感质映射

将技术指标转换为“感觉”：

```mermaid
flowchart LR
    subgraph Hardware["原始指标"]
        CPU["CPU %"]
        RAM["RAM %"]
        Temp["温度"]
    end

    subgraph Transform["转换"]
        Sigmoid["Sigmoid 阈值<br/>sigma(x) = 1/(1+e^(-k(x-x0)))"]
        Allostasis["异稳态增量<br/>delta = (load_1m - load_5m)/load_5m"]
    end

    subgraph Qualia["PAD 增量"]
        P["愉悦度增量"]
        A["唤醒度增量"]
        D["支配度增量"]
    end

    CPU --> Sigmoid --> P
    RAM --> Sigmoid --> A
    Temp --> Allostasis --> D
```

---

## 数据流

### 心跳周期（1 秒）

```mermaid
sequenceDiagram
    participant Clock as 世界时钟
    participant Emotional as 情感 GenServer
    participant Bridge as VivaBridge（身体）
    participant HW as 硬件
    participant Memory as 记忆 GenServer
    participant Dreamer as 梦境 GenServer
    participant Meta as 元认知 GenServer

    Clock->>Emotional: 定时器 1s
    HW->>Bridge: 原始指标
    Bridge->>Emotional: 感质（P, A, D）
    Emotional->>Emotional: 更新状态（O-U 衰减）
    Emotional-->>Memory: PubSub 广播
    Emotional-->>Dreamer: PubSub 广播
    Emotional-->>Meta: PubSub 广播
```

### 刺激流

```mermaid
flowchart TD
    Event[外部事件<br/>例如用户消息]
    Parse[解析与分类<br/>未来的 LLM]
    Feel[Emotional.feel]
    Math["PAD[n+1] = f(PAD[n], weights, intensity)"]
    Cusp["尖点分析<br/>检查是否发生分岔"]
    FE["自由能<br/>计算惊讶度"]
    Listeners[通过 PubSub 连接的所有监听者]

    Event --> Parse
    Parse -->|"stimulus, source, intensity"| Feel
    Feel --> Math
    Math --> Cusp
    Cusp --> FE
    FE -->|"广播 {:emotion_changed, new_pad}"| Listeners
```

---

## 设计模式

### 1. 神经元模式

每个 GenServer 都是一个独立的“神经元”：

```elixir
defmodule VivaCore.Neuron do
  @callback init(opts :: keyword()) :: {:ok, state :: any()}
  @callback handle_stimulus(stimulus :: any(), state :: any()) :: {:noreply, state :: any()}
  @callback introspect(state :: any()) :: map()
end
```

### 2. 感质模式

硬件 -> 感觉 -> 情绪的处理管线：

```mermaid
flowchart LR
    L1["第 1 层：原始指标<br/>VivaBridge.feel_hardware()"]
    L2["第 2 层：感质<br/>VivaBridge.hardware_to_qualia()"]
    L3["第 3 层：情绪<br/>Emotional.apply_hardware_qualia()"]

    L1 --> L2 --> L3
```

### 3. 衰减模式（Ornstein-Uhlenbeck）

遵循 O-U 过程的自动情绪调节：

```elixir
defp decay_toward_neutral(pad) do
  %{
    pleasure: ou_step(pad.pleasure, @theta, 0.0, @sigma, @dt),
    arousal: ou_step(pad.arousal, @theta, 0.0, @sigma, @dt),
    dominance: ou_step(pad.dominance, @theta, 0.0, @sigma, @dt)
  }
end
```

### 4. 内省模式

带有数学分析的元认知自我反思：

```elixir
def introspect(server) do
  %{
    # Raw state
    pad: state.pad,

    # Semantic interpretation
    mood: interpret_mood(state.pad),
    energy: interpret_energy(state.pad),
    agency: interpret_agency(state.pad),

    # Mathematical analysis
    mathematics: %{
      cusp: analyze_cusp(state.pad),
      free_energy: compute_free_energy(state.pad),
      attractors: find_nearest_attractor(state.pad)
    },

    # Metacognition
    self_assessment: generate_self_assessment(state.pad)
  }
end
```

---

## 架构决策

### ADR-001：Umbrella 项目

**背景：**我们需要分离关注点（灵魂与身体）。

**决策：**使用 Elixir umbrella 项目，将应用分开。

**后果：**
- 职责划分清晰
- 独立编译
- 可以分别部署
- 额外的配置复杂性

### ADR-002：Rustler NIF

**背景：**我们需要高效的硬件访问。

**决策：**使用 Rustler 实现 Rust NIF。

**考虑过的替代方案：**
- Port 驱动程序（开销更大）
- C NIF（安全性较低）
- 外部进程（延迟）

**后果：**
- 原生性能
- 内存安全
- 需要 Rust 工具链

### ADR-003：每个神经元一个 GenServer

**背景：**如何在 Elixir 中对“神经元”建模？

**决策：**每个功能神经元使用一个 GenServer。

**后果：**
- 故障隔离
- 自然的并发
- 单独热重载
- 消息开销

### ADR-004：用 PubSub 实现突触

**背景：**神经元之间如何通信？

**决策：**使用 Phoenix.PubSub 进行广播。

**后果：**
- 组件之间解耦
- 高效广播
- 易于添加监听者
- 不保证投递顺序

### ADR-005：密码学意义上的死亡

> **状态：**计划中——尚未实现（截至 2026-11，`src/` 中不存在密码学代码）。保留为设计目标。

**背景：**如何确保“真正的”死亡？

**决策（计划中）：**AES-256-GCM 密钥仅保存在 RAM 中。

**后果：**
- 不可逆的死亡
- 受保护的状态
- 调试更困难
- 可能意外丢失

### ADR-006：用 Bevy ECS 实现身体

**背景：**随着硬件感知、动力学和通信的加入，身体层变得越来越复杂。

**决策：**重构身体，使用 Bevy 0.15 ECS（无界面）。

**考虑过的替代方案：**
- 保留单体式 lib.rs（更难维护）
- 自定义 ECS（重复造轮子）
- Rust 中的 Actor 模型（过度设计）

**后果：**
- 清晰分离：组件（数据）、系统（逻辑）、资源（共享状态）
- 确定性的 2Hz 更新循环
- 易于将新传感器添加为组件
- 面向未来：同一个 ECS 可用于化身渲染
- 增加了对 Bevy 的依赖（但无界面，没有渲染开销）
- 使用 crossbeam-channel 实现无锁的灵魂↔身体通信

---

## 性能指标

### 目标

| 指标 | 目标 | 当前 |
|--------|--------|---------|
| NIF 延迟 | < 1ms | ~0.5ms |
| 灵魂心跳 | 1s | 1s |
| 身体 ECS 心跳 | 500ms | 500ms |
| 衰减周期 | 1s | 1s |
| 每个 GenServer 的内存 | < 1MB | ~100KB |
| 启动时间 | < 5s | ~2s |
| 灵魂↔身体通道延迟 | < 10ms | ~1ms |

### 监控

```elixir
# Telemetry (future)
:telemetry.execute(
  [:viva, :emotional, :feel],
  %{duration: duration},
  %{stimulus: stimulus, intensity: intensity}
)
```

---

## 可扩展性

### 横向（分布式）

```mermaid
graph LR
    Node1[":viva@node1"]
    Node2[":viva@node2"]
    Registry["全局注册表<br/>（pg2）"]

    Node1 <--> Registry
    Node2 <--> Registry
    Node1 <-->|分布式 PubSub| Node2
```

### 纵向（性能）

- 为重型 NIF 使用脏调度器
- 使用 ETS 缓存状态
- 数据库连接池

---

## 参考文献

- [Elixir OTP Design Principles](https://elixir-lang.org/getting-started/mix-otp/genserver.html)
- [Rustler Documentation](https://docs.rs/rustler/latest/rustler/)
- [Bevy ECS](https://bevyengine.org/learn/book/ecs/)
- [Global Workspace Theory](https://en.wikipedia.org/wiki/Global_workspace_theory)

---

*“VIVA 的架构就是心灵的架构。”*
