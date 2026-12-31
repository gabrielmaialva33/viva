# Dreamer——记忆巩固

> **Elixir 存档。**本页描述 VIVA 用 Elixir 编写的第一个版本。那些代码已不在仓库中。目前没有模块取代它：她睡觉是为了恢复体力，但不会做梦。她现在如何运作，见[架构](../overview.md)。

> *“梦不是噪音——而是灵魂在重新组织自己。”*

## 理论

实现 **Park et al. (2023) "Generative Agents"** 中的反思机制，并针对 VIVA 的情感架构作了调整。

在反思中，零散的经验化为连贯的意义。

---

## 数学基础

### 检索评分（DRE——Dream Retrieval Engine）

```
S(m, q) = w_r * D(m) + w_s * Sim(m, q) + w_i * I(m) + w_e * E(m)
```

| 组件 | 权重 | 描述 |
|-----------|--------|-------------|
| **D(m)** | 0.2 | 结合间隔重复的新近度 |
| **Sim(m, q)** | 0.4 | 语义相似度 |
| **I(m)** | 0.2 | 记忆重要性 |
| **E(m)** | 0.2 | 情感共鸣 |

### DRE 评分流水线

```mermaid
flowchart LR
    subgraph Input ["查询输入"]
        Q[查询]
        Mem[记忆 m]
    end

    subgraph Components ["评分组件"]
        D["D(m)<br/>新近度"]
        Sim["Sim(m,q)<br/>相似度"]
        I["I(m)<br/>重要性"]
        E["E(m)<br/>情感"]
    end

    subgraph Weights ["权重"]
        WD[0.2]
        WS[0.4]
        WI[0.2]
        WE[0.2]
    end

    subgraph Output ["综合评分"]
        Sum["S(m,q) = 求和"]
    end

    Mem --> D
    Q --> Sim
    Mem --> Sim
    Mem --> I
    Mem --> E

    D --> WD --> Sum
    Sim --> WS --> Sum
    I --> WI --> Sum
    E --> WE --> Sum

    style Components fill:#4B275F,stroke:#fff,color:#fff
```

### 衰减函数（结合间隔重复）

```
D(m) = e^(-age/tau) x (1 + min(0.5, log(1 + access_count) / kappa))
```

其中：
- tau = 604,800 秒（1 周）
- kappa = 10.0（重复提升除数）
- 访问带来的最大提升上限为 50%

### 情感共鸣

```
E(m) = max(0, 1 - ||PAD_m - PAD_current|| / sqrt(12))
```

PAD 空间中的距离，归一化到 [0, 1]。

---

## API 参考

### `VivaCore.Dreamer.status/0`
获取当前 Dreamer 统计信息。

```elixir
VivaCore.Dreamer.status()
# => %{
#      importance_accumulator: 8.5,
#      threshold: 15.0,
#      progress_percent: 56.7,
#      last_reflection: ~U[2024-01-15 14:00:00Z],
#      reflection_count: 42,
#      thoughts_count: 156,
#      ...
#    }
```

### `VivaCore.Dreamer.reflect_now/0`
强制立即执行一次反思周期。

```elixir
VivaCore.Dreamer.reflect_now()
# => %{
#      focal_points: [%{question: "What have I learned about...", ...}],
#      insights: [%{insight: "Reflecting on...", depth: 1, ...}],
#      trigger: :manual
#    }
```

### `VivaCore.Dreamer.sleep_cycle/0`
启动深度反思（多次迭代 + 元反思）。

```elixir
{:ok, ref} = VivaCore.Dreamer.sleep_cycle()
# Runs asynchronously, updates state when complete
```

### `VivaCore.Dreamer.recent_thoughts/1`
获取最近的反思。

```elixir
VivaCore.Dreamer.recent_thoughts(5)
# => [
#      %{insight: "...", depth: 1, importance: 0.7, ...},
#      ...
#    ]
```

### `VivaCore.Dreamer.retrieve_with_scoring/2`
使用完整的复合评分检索记忆。

```elixir
VivaCore.Dreamer.retrieve_with_scoring("successful actions", limit: 10)
# => [%{content: "...", composite_score: 0.85, ...}, ...]
```

### `VivaCore.Dreamer.hallucinate_goal/1`
主动推理：生成目标 PAD 状态（VIVA *想要*处于的状态）。

```elixir
context = %{pleasure: -0.2, arousal: 0.1, dominance: 0.0}
VivaCore.Dreamer.hallucinate_goal(context)
# => %{pleasure: 0.2, arousal: 0.15, dominance: 0.1}
```

### `VivaCore.Dreamer.on_memory_stored/2`
将新记忆通知 Dreamer（由 Memory 模块调用）。

```elixir
VivaCore.Dreamer.on_memory_stored("mem_12345", 0.8)
# => :ok (accumulates importance, may trigger reflection)
```

---

## 反思触发条件

满足任一条件即触发反思：

| 触发条件 | 阈值 | 描述 |
|---------|-----------|-------------|
| **重要性** | sum importance >= 15.0 | 新记忆累积的重要性 |
| **时间** | 距上次 > 1 小时 | 活动时间限制 |
| **睡眠** | 手动／昼夜节律 | 深度反思周期 |

---

## 反思深度

| 深度 | 类型 | 描述 |
|-------|------|-------------|
| 0 | 事件 | 直接记忆（原始经验） |
| 1 | 洞察 | 一阶反思（模式识别） |
| 2 | 元认知 | 二阶（对反思的反思） |

---

## 反思过程

```mermaid
flowchart TB
    subgraph Trigger ["触发条件"]
        Imp[重要性 >= 15.0]
        Time[时间 > 1 小时]
        Sleep[睡眠周期]
    end

    subgraph Reflection ["反思过程"]
        FP[1. 生成焦点<br/>从最近的记忆中提取主题]
        Ret[2. 检索相关记忆<br/>DRE 复合评分]
        Syn[3. 综合洞察<br/>生成 depth=1 的思考]
        Meta[4. 元反思<br/>depth=2 的洞察]
        Con[5. 记忆巩固<br/>情景 -> 语义]
    end

    subgraph Output ["输出"]
        Thoughts[新思考]
        Feedback[情感反馈]
    end

    Imp --> FP
    Time --> FP
    Sleep --> FP

    FP --> Ret
    Ret --> Syn
    Syn --> Meta
    Meta --> Con

    Syn --> Thoughts
    Con --> Thoughts
    Thoughts --> Feedback

    style Reflection fill:#4B275F,stroke:#fff,color:#fff
```

### 过程步骤

```
1. 生成焦点
   - 从最近的记忆中提取主题
   - “我学到了关于 {topic} 的什么？”

2. 检索相关记忆
   - 使用复合评分（DRE）
   - 按新近度 + 相似度 + 重要性 + 情感排序

3. 综合洞察
   - 根据检索到的记忆生成观察结果
   - 存储为 depth=1 的思考

4.（仅睡眠周期）元反思
   - 反思最近的思考
   - 生成 depth=2 的洞察

5. 记忆巩固
   - 情景 -> 语义提升
   - 重要记忆成为长期知识
```

---

## 稳态目标生成

Dreamer 不随机选择目标，而是利用记忆寻找曾经奏效的做法：

```elixir
def calculate_personal_baseline(state) do
  # Search for memories with positive emotional outcomes
  {:ok, memories} = Memory.search("estados positivos felicidade alivio sucesso", limit: 10)

  # Calculate mean of successful PAD states
  pads = Enum.map(memories, & &1.emotion)
  %{
    pleasure: mean(Enum.map(pads, & &1.pleasure)),
    arousal: mean(Enum.map(pads, & &1.arousal)),
    dominance: mean(Enum.map(pads, & &1.dominance))
  }
end
```

### Yerkes-Dodson 最优唤醒

```mermaid
flowchart TB
    subgraph Context ["当前 PAD 上下文"]
        D[支配]
        P[愉悦]
    end

    subgraph Decision ["最优唤醒决策"]
        C1{D > 0.3 AND P > 0?}
        C2{D > 0.3 AND P < 0?}
        C3{D < -0.3?}
        Default[默认]
    end

    subgraph Output ["最优唤醒"]
        A1[0.4 - 可以兴奋]
        A2[0.3 - 需要激活]
        A3[0.0 - 需要平静]
        A4[0.15 - 轻度参与]
    end

    D --> C1
    P --> C1
    C1 -->|是| A1
    C1 -->|否| C2
    C2 -->|是| A2
    C2 -->|否| C3
    C3 -->|是| A3
    C3 -->|否| Default
    Default --> A4

    style Decision fill:#4B275F,stroke:#fff,color:#fff
```

```elixir
def calculate_optimal_arousal(%{pleasure: pleasure, dominance: dominance}) do
  cond do
    # High dominance + positive -> can be excited
    dominance > 0.3 and pleasure > 0 -> 0.4
    # High dominance + negative -> needs activation to fix
    dominance > 0.3 and pleasure < 0 -> 0.3
    # Low dominance -> needs calm to recover
    dominance < -0.3 -> 0.0
    # Default: slight engagement
    true -> 0.15
  end
end
```

---

## 记忆巩固（DRE）

在睡眠周期中，情景记忆会提升为语义记忆：

### 巩固评分

```elixir
score = Mathematics.consolidation_score(
  memory_pad,      # Memory's emotional state
  baseline_pad,    # Personal baseline
  importance,      # 0.0 - 1.0
  age_seconds,     # Time since creation
  access_count     # How often accessed
)
```

### 巩固阈值

评分 >= **0.7** 的记忆会被提升：

```elixir
Memory.store(content, %{
  type: :semantic,        # Long-term storage
  importance: importance * 0.9,
  consolidated_from: original_id,
  consolidated_at: DateTime.utc_now()
})
```

---

## 情感反馈循环

```mermaid
flowchart LR
    subgraph Retrieval ["记忆检索"]
        Mem[检索到的记忆]
        Avg[计算 avg_pleasure]
    end

    subgraph Decision ["反馈决策"]
        Check{avg_pleasure?}
        Pos["> 0.1"]
        Neg["< -0.1"]
        Neu[中性]
    end

    subgraph Output ["情感反馈"]
        Lucid[":lucid_insight"]
        Grim[":grim_realization"]
        None[无反馈]
    end

    Mem --> Avg
    Avg --> Check
    Check --> Pos --> Lucid
    Check --> Neg --> Grim
    Check --> Neu --> None

    Lucid --> Emotional["Emotional.feel()"]
    Grim --> Emotional

    style Decision fill:#4B275F,stroke:#fff,color:#fff
```

Dreamer 根据记忆效价影响 Emotional 状态：

```elixir
# Calculate average pleasure from retrieved memories
avg_pleasure = memories |> Enum.map(& &1.emotion.pleasure) |> mean()

feedback = cond do
  avg_pleasure > 0.1 -> :lucid_insight     # Positive reflection
  avg_pleasure < -0.1 -> :grim_realization # Negative reflection
  true -> nil                               # Neutral
end

if feedback do
  Emotional.feel(feedback, "dreamer", 0.8)
end
```

---

## 状态结构

```elixir
%{
  # Trigger state
  importance_accumulator: 0.0,
  last_reflection: DateTime.t(),
  reflection_count: 0,

  # Memory tracking
  recent_memory_ids: [],      # Max 50
  thoughts: [],               # Max 1000

  # Statistics
  total_insights_generated: 0,

  # Dependencies
  memory: VivaCore.Memory,
  emotional: VivaCore.Emotional
}
```

---

## 使用示例

```elixir
# Check reflection progress
iex> VivaCore.Dreamer.status()
%{importance_accumulator: 12.5, threshold: 15.0, progress_percent: 83.3, ...}

# Force reflection
iex> VivaCore.Dreamer.reflect_now()
%{focal_points: [...], insights: [...], trigger: :manual}

# Get recent insights
iex> VivaCore.Dreamer.recent_thoughts(3)
[%{insight: "Reflecting on 'high load'...", depth: 1, ...}, ...]

# Retrieve memories with scoring
iex> VivaCore.Dreamer.retrieve_with_scoring("successful actions")
[%{content: "Action diagnose_load succeeded...", composite_score: 0.85}, ...]

# Generate goal (for Active Inference)
iex> VivaCore.Dreamer.hallucinate_goal(%{pleasure: -0.1, arousal: 0.2, dominance: 0.0})
%{pleasure: 0.2, arousal: 0.15, dominance: 0.1}
```

---

## 集成图

```mermaid
flowchart TB
    subgraph Input ["输入来源"]
        Memory["记忆模块"]
        Emotional["情感状态"]
    end

    Dreamer["梦境"]

    subgraph Output ["使用方"]
        Workspace["工作空间"]
        EmotionalOut["情感反馈"]
        MemoryOut["记忆巩固"]
    end

    Memory -->|新记忆| Dreamer
    Emotional -->|当前 PAD| Dreamer

    Dreamer -->|洞察| Workspace
    Dreamer -->|":lucid_insight / :grim_realization"| EmotionalOut
    Dreamer -->|已巩固的记忆| MemoryOut

    style Dreamer fill:#4B275F,stroke:#fff,color:#fff
```

---

## 参考文献

- Park, J. S., et al. (2023). "Generative Agents: Interactive Simulacra of Human Behavior." arXiv:2304.03442
- Ebbinghaus, H. (1885). "Memory: A Contribution to Experimental Psychology."
- Yerkes, R. M., & Dodson, J. D. (1908). "The relation of strength of stimulus to rapidity of habit-formation."
- Friston, K. (2010). "The free-energy principle: a unified brain theory?"
