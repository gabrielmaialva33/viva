# VIVA Cortex API 参考（v1.0）

> **Elixir 存档。**本页描述 VIVA 用 Elixir 编写的第一个版本。那些代码已不在仓库中。Python 部分仍在 `services/cortex` 和 `services/ultra` 中，属于研究代码，Gleam 不会调用。她现在如何运作，见[架构](../overview.md)。

> *合成意识的生物学 API*

本文档描述了 VIVA 认知架构的接口，它由三个不同的系统组成：
1.  **液态皮层（Liquid Cortex）**（连续情绪动力学）
2.  **全局工作空间（Global Workspace）**（有意识的注意／思想种子）
3.  **Ultra 桥接（Ultra Bridge）**（推理与推断）

---

## 1. 液态皮层（`VivaBridge.Cortex`）

使用液态时间常数（LTC）神经网络模拟“灵魂物理学”。它运行在通过 Erlang Port 连接的 Python 微服务（`liquid_engine.py`）上。

### `experience/2`
通过液态大脑处理一段叙事体验及其相关情绪。这是内感受的主要输入。

**签名：**
```elixir
experience(narrative :: String.t(), emotion :: map()) :: {:ok, vector :: [float()], new_pad :: map()}
```

- **narrative**：内部独白或感官描述。
- **emotion**：当前 PAD 状态 `%{pleasure: float, arousal: float, dominance: float}`。
- **返回**：
    - `vector`：表示“液态状态”的 768 维密集向量（可直接存入记忆）。
    - `new_pad`：预测的下一个情绪状态（用于反馈循环）。

### `tick/3`
微分方程的底层单步运算。

**签名：**
```elixir
tick(pad :: [float], energy :: float, context :: [float]) :: {:ok, result :: map()}
```

---

## 2. 全局工作空间（`VivaCore.Consciousness.Workspace`）

“意识剧场”。实现了思想种子（Thoughtseeds）架构（2024）。

### `sow/4`
将一颗新的思想种子（想法、情绪、感官输入）播入前意识缓冲区。

**签名：**
```elixir
sow(content :: any(), source :: atom(), salience :: float(), emotion :: map() | nil)
```

- **content**：数据载荷（文本、映射、结构体）。
- **source**：它的来源（例如 `:cortex`、`:ultra`、`:voice`）。
- **salience**：重要性评分（0.0 到 1.0）。显著性高的种子更有可能赢得焦点。

### `current_focus/0`
返回当前正在向系统广播的“获胜”种子。

---

## 3. Ultra 桥接（`VivaBridge.Ultra`）

用于零样本推理的 ULTRA 图神经网络接口。

### `infer_relations/2`
推断文本中概念之间的隐藏关系。

**签名：**
```elixir
infer_relations(text :: String.t(), entities :: [String.t()]) :: {:ok, relations :: [map()]}
```

### `predict_links/2`
预测知识图谱中缺失的链接。

---

## 架构图（流程）

```mermaid
graph TD
    Body["BodyServer（Rust）"] -->|体验| Cortex["液态皮层（Python）"]
    Cortex -->|反馈：新的 PAD| Body
    Cortex -->|液态状态| Memory(Qdrant)

    Cortex -.->|高显著性| Workspace[全局工作空间]
    Ultra["Ultra（推理）"] -.->|推断| Workspace

    Workspace -->|广播焦点| Voice["声音"]
    Workspace -->|广播焦点| Motor["运动"]
```
