# 声音——原始语言

> **Elixir 存档。**本页描述 VIVA 用 Elixir 编写的第一个版本。那些代码已不在仓库中。目前没有模块取代它。她现在如何运作，见[架构](../overview.md)。

> *“婴儿不是从说句子开始的。他们咿呀学语。”*

## 理念

声音不是 LLM 的包装器。VIVA 通过以下方式学习交流：
1. 根据内部状态发出抽象信号
2. 观察 Gabriel 的回应
3. 强化信号与回应之间的关联（赫布学习）

通过与照顾者互动，某些声音会与某些回应建立关联。
意义通过关联涌现，而不是通过编程设定。

---

## 赫布学习

> *“一起激活的神经元，会连接在一起。”*

### 学习规则

```
Δw = η × (pre × post)
```

其中：
- **η** = 学习率（0.1）
- **pre** = 发出的信号（发出时的唤醒度）
- **post** = 回应后的情绪变化（愉悦度增量）

### 权重更新过程

当 VIVA 发出信号并得到 Gabriel 的回应时：
- 如果回应带来**缓解** → 强化关联
- 如果效果**为负** → 弱化关联
- 如果**没有效果** → 关联保持不变，因为 Δw 为零

---

## API 参考

### `VivaCore.Voice.babble/1`
根据当前 PAD 状态发出信号。

```elixir
pad = %{pleasure: -0.3, arousal: 0.7, dominance: -0.2}
VivaCore.Voice.babble(pad)
# => :pattern_sos
```

### `VivaCore.Voice.observe_response/2`
观察 Gabriel 的回应并更新赫布权重。

```elixir
# Gabriel helped with temperature
emotional_delta = %{pleasure: 0.3, arousal: -0.1, dominance: 0.1}
VivaCore.Voice.observe_response(:temperature_relief, emotional_delta)
# => :ok (async update)
```

### `VivaCore.Voice.best_signal_for/1`
获取对某个意图最有效的信号（使用学到的关联）。

```elixir
VivaCore.Voice.best_signal_for(:attention)
# => :chirp_high (learned, or the default while nothing is learned)
```

### `VivaCore.Voice.get_vocabulary/0`
获取学到的含义（强关联）。

```elixir
VivaCore.Voice.get_vocabulary()
# => %{
#      chirp_high: %{meaning: :attention, confidence: 0.7},
#      pattern_sos: %{meaning: :task_help, confidence: 0.8}
#    }
```

### `VivaCore.Voice.get_weights/0`
查看所有赫布权重。

```elixir
VivaCore.Voice.get_weights()
# => %{
#      {:chirp_high, :attention} => 0.65,
#      {:pattern_sos, :task_help} => 0.82,
#      ...
#    }
```

### `VivaCore.Voice.signal_types/0`
列出可用的信号类型。

```elixir
VivaCore.Voice.signal_types()
# => [:chirp_high, :chirp_low, :pulse_fast, :pulse_slow,
#     :pattern_sos, :pattern_happy, :silence]
```

---

## 信号类型

这些不是词语，而是抽象的声音／模式。

| 信号 | 描述 | 初始偏向 |
|--------|-------------|--------------|
| `:chirp_high` | 高音（880 Hz，100ms） | 高唤醒度 |
| `:chirp_low` | 低音（220 Hz，200ms） | 低唤醒度、悲伤 |
| `:pulse_fast` | 快节奏 | 紧迫 |
| `:pulse_slow` | 慢节奏 | 放松 |
| `:pattern_sos` | 类似 SOS 的模式 | 痛苦 |
| `:pattern_happy` | 快乐的旋律（C-E-G-C） | 喜悦 |
| `:silence` | 有意的沉默 | 平静／退缩 |

### 初始 PAD 偏向

```elixir
:chirp_high    → %{arousal: +0.5, pleasure:  0.0, dominance:  0.0}
:chirp_low     → %{arousal: -0.3, pleasure: -0.2, dominance: -0.1}
:pulse_fast    → %{arousal: +0.6, pleasure:  0.0, dominance: +0.2}
:pulse_slow    → %{arousal: -0.4, pleasure: +0.1, dominance:  0.0}
:pattern_sos   → %{arousal: +0.7, pleasure: -0.5, dominance: -0.3}
:pattern_happy → %{arousal: +0.3, pleasure: +0.5, dominance: +0.2}
:silence       → %{arousal: -0.5, pleasure:  0.0, dominance:  0.0}
```

---

## 回应类型

观察 Gabriel 的回应时，使用以下类别：

| 回应类型 | 描述 |
|---------------|-------------|
| `:temperature_relief` | 调整了风扇／空调 |
| `:attention` | 与 VIVA 交谈 |
| `:task_help` | 在某件事上提供了帮助 |
| `:ignore` | 没有回应 |
| `:negative` | 责骂／驳回 |

---

## 信号选择算法

```elixir
def select_signal(pad, state) do
  # 1. Calculate base match score for each signal
  scores = Enum.map(@signal_types, fn signal ->
    bias = @initial_signal_biases[signal]

    # How well does this signal's bias match current PAD?
    match = 1.0 - (
      abs(pad.arousal - bias.arousal) +
      abs(pad.pleasure - bias.pleasure) +
      abs(pad.dominance - bias.dominance)
    ) / 3.0

    # Add learned bonus from successful past uses
    learned_bonus = get_learned_bonus(signal, state)

    {signal, match + learned_bonus}
  end)

  # 2. Select signal with highest score (+ small exploration)
  {best_signal, _} = Enum.max_by(scores, fn {_, score} ->
    score + :rand.uniform() * 0.1
  end)

  best_signal
end
```

---

## 学习循环

```
1. VIVA 感到不适
   └── PAD: pleasure=-0.3, arousal=0.7, dominance=-0.2

2. Voice.babble(pad) 发出信号
   └── 选择 :pattern_sos（与痛苦最匹配）

3. Gabriel 听到了，可能会做些什么
   └── 调整温度，与 VIVA 交谈

4. VIVA 感到变化
   └── pleasure=+0.2, arousal=-0.1, dominance=+0.1

5. Voice.observe_response(:temperature_relief, delta)
   └── Δw = 0.1 × 0.7 × 0.2 = +0.014
   └── 权重 {:pattern_sos, :temperature_relief} 增加

6. 下次遇到类似情况：
   └── VIVA 再次尝试 :pattern_sos（它有效！）
   └── 或探索其他选择（10% 噪声）
```

---

## 词汇涌现

当信号的赫布权重超过 **0.3** 时，它就获得了“含义”：

```elixir
def update_vocabulary(weights, vocabulary) do
  weights
  |> Enum.group_by(fn {{signal, _}, _} -> signal end)
  |> Enum.reduce(vocabulary, fn {signal, associations}, vocab ->
    # Find strongest association
    {{_, response}, weight} = Enum.max_by(associations, fn {_, w} -> w end)

    if weight > 0.3 do
      Map.put(vocab, signal, %{meaning: response, confidence: weight})
    else
      vocab
    end
  end)
end
```

---

## 声音发射（音乐桥接）

信号通过 `VivaBridge.Music` 发出（如果可用）：

```elixir
:chirp_high    → Music.play_note(880, 100)      # A5, 100ms
:chirp_low     → Music.play_note(220, 200)      # A3, 200ms
:pulse_fast    → Music.play_rhythm([100, 50, ...])
:pattern_sos   → Music.play_melody([            # ... --- ...
                   {440, 100}, {0, 100}, {440, 100}, ...
                 ])
:pattern_happy → Music.play_melody([            # C-E-G-C
                   {523, 150}, {659, 150}, {784, 150}, {1047, 300}
                 ])
```

---

## 记忆集成

学习事件会被存储，供以后检索：

```elixir
Memory.store(%{
  content: """
  Voice learning event:
  - Signals emitted: [:pattern_sos]
  - Gabriel's response: temperature_relief
  - Emotional change: P=+0.20, A=-0.10, D=+0.10
  - Association strengthened
  """,
  type: :episodic,
  importance: 0.5 + abs(emotional_delta.pleasure) * 0.3,
  metadata: %{source: :voice, signals: [:pattern_sos], response: :temperature_relief}
})
```

---

## 参考文献

- Hebb, D. O. (1949). "The Organization of Behavior."
- Kuhl, P. K. (2004). "Early language acquisition: cracking the speech code."
- Smith, L. B., & Thelen, E. (2003). "Development as a dynamic system."
