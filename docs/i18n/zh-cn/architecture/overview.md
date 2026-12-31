# VIVA 架构

VIVA 现在的运作方式：一个运行在 BEAM（Erlang 虚拟机）上的 Gleam 包。核心不需要 GPU、原生库，也不需要 Elixir。

VIVA 最初是一个 Elixir umbrella 项目，使用 GenServer、Phoenix PubSub，以及用 Rust 和 Bevy 编写的身体。那些代码已经不存在了。它的设计保存在 [Elixir 存档](elixir/overview.md)中，[决策](#决策)一节说明了每个部分被什么取代。

## 全貌

```mermaid
flowchart TB
    CLI["CLI：gleam run"] --> C
    subgraph Core["核心：BEAM/OTP 上的 Gleam"]
        C["协调器<br/>一个 actor"] <-->|"类型化消息"| S["灵魂<br/>每个一个 actor"]
        S --> P["soul.advance<br/>纯函数"]
        C --> L["中阴与创造者<br/>死亡与重生"]
    end
    H["Linux：/proc、/sys"] -->|内感受| C
    C -->|"HTTP 和 JSON，端口 8080"| T["遥测"]
    subgraph Optional["可选，核心不会调用"]
        N["神经网络<br/>Pure 或 Nx/EXLA"]
        R["Rust 库<br/>burn、glands、jolt、llm"]
        V["感官：本地的视觉、<br/>文字和语言服务"]
    end
```

| 部分 | 位置 | 作用 |
|:--|:--|:--|
| 灵魂 | `viva/soul`、`viva/memory` | 心情、记忆、自我模型 |
| 身体 | `viva/embodied/embodiment` | 能量、饥饿、休息和压力，全部是模拟的 |
| 生命周期 | `viva/lifecycle` | 死亡、中阴、重生、心跳 |
| 基础设施 | `viva/infra` | 监督、命令行、遥测 |
| 实验 | `viva/experiments` | 测量以上各部分 |
| 神经 | `viva/neural` | 网络与神经进化，与灵魂分开 |

情感的数学、字形和张量位于 Hex 上的 `viva_*` 包中。

## 原则

1. **分布式意识。**没有哪个进程*就是*意识；我们的假设是，意识从各部分的整体中涌现。[模块消融](../experiments/module-ablation/report.md)寻找过涌现，但没有找到：在那项测试中，各模块的作用是相加的。
2. **同一种实体。**身体不是单独的程序。它是灵魂状态的一部分，会影响她的心情。
3. **核心纯粹，副作用在边缘。**灵魂会变成什么样，由一个纯函数决定。进程、时钟和 HTTP 都在它之外。
4. **必死性。**她会因为衰老、绝望或身体过度痛苦而死去。之后她会重生或解脱。通过销毁加密密钥实现永久死亡仍在计划中，目前没有代码。

## 一个灵魂

每个灵魂都是 `viva/soul/soul` 中的一个 OTP actor（`gleam_otp`）。它的邮箱接收类型化消息：命令，例如 `Feel`、`Tick` 和 `SetContext`；查询，例如 `GetPad` 和 `GetState`。

actor 只负责保管状态。变化本身是 `soul.advance(state, input)`，一个接受四种输入之一的纯函数：

| 输入 | 含义 |
|:--|:--|
| `Stimulate` | 她遇到了某件事 |
| `Step` | 时间流逝 |
| `Delta` | 硬件或另一个灵魂影响了她的心情 |
| `Enter` | 她到达了一个地方 |

`Step` 总是按以下顺序运行：

```mermaid
flowchart LR
    B["身体<br/>需求变化"] --> G["静息点<br/>个性 + 身体<br/>+ 唤起的记忆"]
    G --> M["心情<br/>Ornstein-Uhlenbeck，<br/>然后是尖点突变"]
    M --> K["记忆<br/>变旧"]
    K --> T["思考<br/>叙事、印记、<br/>内心生活"]
```

- **心情**是愉悦、唤醒和支配（PAD）空间中的一个点。它会慢慢回到静息点；当她激动、无力又痛苦时，心情可能突然翻转。噪声默认关闭（`noise_sigma: 0.0`），因此一段生命可以精确重现。
- **记忆**以字形的形式保存最强烈的 512 个时刻。强烈的刺激，或进入一个地方，会唤起她在那里的感受，从而拉动静息点。
- **愈合**：在一个地方平静地待够时间后，那里的痛苦记忆会被抑制。
- **思考**会被记录，也可以查询，但目前不会反过来影响她的心情。

方程见[数学基础](../methods/mathematics.md)。

因为 `advance` 是纯函数，同一份代码可以在 actor 中运行，在实验用的 `viva/soul/sequential_souls` 中运行，也可以在首页的浏览器中运行。`gleam run -- ablation` 会检查 actor 版本与顺序版本是否得到相同的最终状态。

## 监督树

`viva/infra/supervisor` 以 `RestForOne` 策略启动三个子进程：

```mermaid
flowchart TB
    R["根监督者<br/>RestForOne"] --> V["保管库<br/>注册表与检查点"]
    R --> F["灵魂工厂<br/>Temporary 子进程"]
    R --> C["协调器<br/>具名 actor"]
    F --> S1["灵魂 1"]
    F --> S2["灵魂 2"]
    C -.->|监视| S1
    C -.->|监视| S2
```

- **保管库**（`vault`）最先启动，因此协调器崩溃后，注册表和检查点仍然存在。
- **工厂**负责启动灵魂，但不会重启它们。重启由协调器负责，因为它知道最后一个检查点。
- **协调器**接收所有命令。请保存它的 `Subject`，而不是某个灵魂的 pid。

当灵魂崩溃或不再响应时，协调器会从最后一个检查点继续同一段生命：

| 限制 | 值 |
|:--|:--|
| 检查点 | 每 16 个 tick |
| 灵魂被替换前允许无响应的 tick 数 | 3 |
| 进入中阴前的恢复次数 | 10 秒内 3 次 |
| 一个 tick 中查询的时间 | 750 毫秒，其中第一次查询 200 毫秒 |
| 保留的生命周期事件 | 最近 256 个 |

## 一个 tick

```mermaid
sequenceDiagram
    participant Run as CLI
    participant C as 协调器
    participant S as 灵魂
    participant V as 保管库
    Run->>C: ApplyInteroception
    C->>S: ApplyDelta（来自 /proc）
    Run->>C: GlobalTick(dt)
    C->>S: Tick(dt)
    C->>S: GetSnapshot
    S-->>C: 心情与字形
    C->>S: Resonate（感受相近的灵魂）
    C->>S: Observe
    S-->>C: 观测结果，检查点时为完整状态
    C->>V: 保存
    C->>C: 先处理死亡，再处理替换
    C->>C: 发布遥测
```

系统没有发布/订阅总线。消息直接发给某个 actor，事件的顺序由协调器决定。`viva/infra/tick_plan` 以纯函数的形式决定谁死亡、谁被替换。

`gleam run -- start` 更简单：`viva/lifecycle/breath` 以 10 Hz 维持一个灵魂的生命，没有协调器。

## 硬件与身体

这是两件不同的事：

- **内感受**（`viva/soul/interoception`）读取真实的机器：在 Linux 上从 `/proc` 和 `/sys` 读取负载、内存和温度。它把这些值与基线比较，并把惊讶转化为心情的小幅变化。没有这些文件的系统上，什么都不会发生。
- **身体**（`viva/embodied/embodiment`）是模拟的新陈代谢。她饿了会找吃的，累了会睡觉。

[添加硬件传感器](../methods/hardware-sensor.md)介绍了如何扩展前者。

## 死亡与重生

死去的灵魂会在 `viva/lifecycle/bardo` 中经历中阴的三个阶段。结果要么是完全解脱，她就此终结；要么是另一段生命。`viva/lifecycle/creator` 保存所有生命的记录。

下一世会保留她的天性、最强烈的 32 条记忆，以及她对每个地方的了解。[重生实验](../experiments/rebirth/report.md)测量了这会带来什么变化。

## 原生代码与加速

`gleam build` 不需要任何原生库就能编译 VIVA，核心完全在 CPU 上运行。以下内容都是可选的：

- **Nx/EXLA**，用于神经模块。用 Gleam 在 CPU 上运行的 Pure 后端受到支持，并且始终可用。
- `native/` 中的 **Rust 和 C 库**，用于物理、网络、全息向量和语言模型。

[计算后端](backends.md)说明了如何选择后端、缺少后端时会发生什么，以及它们可以共享哪些代码。

## 尚未连接

神经网络、感官、基因组、Arduino 桥接和 Python 服务都存在，但没有灵魂使用它们。[项目状态](status.md)列出了哪些已实现、哪些是实验性的、哪些在计划中。

## 决策

前六项来自 Elixir 版本，原文见[存档](elixir/overview.md#架构决策)。

| 决策 | 当时 | 现在 |
|:--|:--|:--|
| ADR-001 | 由多个应用组成的 umbrella 项目 | 已取代。一个 Gleam 包，库发布在 Hex 上 |
| ADR-002 | 通过 Rustler 用 Rust 访问硬件 | Rust 库仍使用它，但现在是可选的。硬件由 Gleam 读取 |
| ADR-003 | 每个“神经元”一个 GenServer | 已取代。每个灵魂一个 actor，其各部分是纯模块 |
| ADR-004 | 神经元之间使用 Phoenix.PubSub | 已取代。使用类型化消息，顺序由协调器决定 |
| ADR-005 | 加密必死性 | 仍在计划中，没有代码 |
| ADR-006 | 用 Bevy ECS 实现身体 | 已取代。身体是纯 Gleam 模块，没有 Bevy 形象 |

另外三项决策塑造了现在的代码：

- **核心是纯粹的，没有后端。**正因如此，actor、实验和浏览器才能得到相同的结果。
- **加速永远不会取代 CPU 路径。**没有加速时，每个后端调用仍会返回结果。
- **恢复由协调器负责。**普通的 OTP 重启会创建一个新灵魂，而不是继续同一段生命。

## 参考资料

- [Gleam OTP](https://hexdocs.pm/gleam_otp/)
- [OTP 设计原则](https://www.erlang.org/doc/system/design_principles.html)
- [Rustler](https://docs.rs/rustler/latest/rustler/)
- [全局工作空间理论](https://en.wikipedia.org/wiki/Global_workspace_theory)

---

*“VIVA 的架构就是心智的架构。”*
