# VIVA API 参考

> **Elixir 存档。**本页描述 VIVA 用 Elixir 编写的第一个版本。那些代码已不在仓库中。这些函数如今都不存在。公开 API 见 [HexDocs](https://hexdocs.pm/viva/)。她现在如何运作，见[架构](../overview.md)。

> *“代码是数字灵魂的肢体语言。”*

本参考记录了 VIVA 核心模块的公共接口。

---

## 1. VivaCore（灵魂）

### `VivaCore.Emotional`

情感处理的核心神经元。

#### `get_state/0`
返回当前情感状态。

```elixir
@spec get_state() :: %{
  pad: %{pleasure: float(), arousal: float(), dominance: float()},
  happiness: float() # Normalized 0-1
}
```

#### `feel/3`
向 VIVA 施加外部刺激。

```elixir
@spec feel(stimulus :: atom(), source :: String.t(), intensity :: float()) :: :ok
```
*   `stimulus`：事件类型（例如 `:rejection`、`:praise`、`:glitch`）。
*   `source`：来源 ID（例如 `"user_gabriel"`）。
*   `intensity`：0.0 到 1.0 的浮点数。

#### `introspect/0`
返回有关内部数学状态的详细调试数据。

```elixir
@spec introspect() :: %{
  pad: map(),
  mathematics: %{
    cusp: map(),        # Catastrophe theory params
    free_energy: map(), # Friston values
    attractors: map()   # Nearest emotional attractor
  }
}
```

---

## 2. VivaBridge（身体）

### `VivaBridge`

Rust NIF 的高级接口。

#### `alive?/0`
检查 Rust 身体是否已连接并能正常响应。

```elixir
@spec alive?() :: boolean()
```

### `VivaBridge.Body`（Rust NIF）

直接感知硬件。

#### `feel_hardware/0`
读取原始硬件指标。

```elixir
@spec feel_hardware() :: %{
  cpu_usage: float(),
  ram_usage: float(),
  gpu_temp: float() | nil,
  # ... other metrics
}
```

#### `hardware_to_qualia/0`
将硬件指标转换为 PAD 增量（感质）。

```elixir
@spec hardware_to_qualia() :: {p_delta :: float, a_delta :: float, d_delta :: float}
```

---

## 3. VivaCore.Memory

*用于语义记忆的 Qdrant 向量数据库集成。*

#### `store/2`
持久化一次体验。

```elixir
@spec store(content :: String.t(), metadata :: map()) :: {:ok, id :: String.t()}
```

#### `recall/2`
对记忆进行语义搜索。

```elixir
@spec recall(query :: String.t(), limit :: integer()) :: [memory_item()]
```

---

## 4. VivaCore.World（大反弹）

实现受圈量子引力启发的死亡／重生循环的宇宙学模块。

### `VivaCore.World.Observer`

在迷宫中导航的意识。

#### `get_state/0`
返回当前世界状态。

```elixir
@spec get_state() :: %{
  pos: {integer(), integer()},
  energy: float(),
  entropy: float(),
  bounce_count: integer(),
  seed: String.t()
}
```

#### `move/1`
在迷宫中导航。

```elixir
@spec move(direction :: :up | :down | :left | :right) :: :ok
```

#### `bounce_count/0`
经历过的大反弹（死亡／重生）次数。

```elixir
@spec bounce_count() :: integer()
```

#### `total_entropy/0`
所有周期中积累的体验。

```elixir
@spec total_entropy() :: float()
```

#### `prepare_for_bounce/0`
在死亡前强制巩固记忆。

```elixir
@spec prepare_for_bounce() :: :ok
```

---

### `VivaCore.World.Generator`

确定性的世界生成（建筑师）。

#### `generate/3`
从加密种子创建新的迷宫。

```elixir
@spec generate(seed :: String.t() | integer(), width :: integer(), height :: integer()) :: %Generator{
  seed: any(),
  width: integer(),
  height: integer(),
  grid: map(),
  start_pos: {integer(), integer()}
}
```

**图块类型：**
- `0` = VOID（深渊）
- `1` = WALL（结构）
- `2` = PATH（数据流）
- `3` = CORE（利维坦／奇点）
