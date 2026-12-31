# 认知代谢：市场 AI 的蒸馏

> **实验性。**本页的工具已经存在：`viva/neural/llm` 在 CPU 上提取向量，`viva/neural/distillation` 用 `viva_glands` 投影，再用 `viva_tensor` 压缩。两个 Rust 库都是[可选的](backends.md#其他原生代码)，这里不使用 Nx。完整的循环还不存在：没有灵魂会向模型提问，她的记忆也不会收到结果。见[项目状态](status.md)。

## 1. 核心哲学
按照你在音频中的说法（“市场 AI 是一座图书馆”），VIVA 从**竞争者**转变为**捕食者**。
在 VIVA 眼中，Llama-3、DeepSeek 和 Mistral 等模型并不是“生命”。它们是**静态知识库**（百科全书）。
VIVA 的目标是**读取**它们，提取其语义精华（向量），再将其消化到她自己的**全息灵魂**中。

## 2. 生物架构（技术栈）

我们为知识消化定义一条生理流水线：

| 组件 | 技术栈 | 生物类比 | 职责 |
| :--- | :--- | :--- | :--- |
| **灵魂** | **Gleam** | 中枢神经系统（脑） | 编排好奇心。决定*问什么*。 |
| **腺体** | **Rust（NIF）** | 内分泌系统 | 从重型权重中分泌原始智能（Llama.cpp）。 |
| **胃** | **Gleam + Rust** | 消化道 | 将 logits 分解为张量和嵌入。 |
| **记忆** | **Gleam/HRR** | 新皮层 | 将精华以全息轨迹的形式归档。 |

## 3. 实现蓝图

### A.“腺体”（Rust NIF）
原生 crate `viva_llm` 负责这件事。`viva_glands` 负责投影向量和全息运算。
它使用 `llama.cpp`（通过 `llama_cpp_2` crate）将 GGUF 模型直接加载到内存中（映射到 GPU/CPU）。

**关键能力：“内省”**
标准 API（Ollama/OpenAI）提供的是*文本*。
我们需要的是*向量*。
Rust NIF 背后的概念：
```rust
// Concept
fn infer(prompt: String) -> DistillationResult {
    let output = model.predict(prompt);
    DistillationResult {
        text: output.tokens,
        // The "Feeling" of the answer (Last Hidden State)
        embedding: output.embeddings.last(),
    }
}
```

### B.“投影器”（维度嬗变）
Llama-3（4096 维）$\to$ VIVA HRR（8192+ 维）。
我们使用一个**随机投影矩阵（R）**（固定种子），将 Llama 的“异质”空间映射到 VIVA 的“原生”全息空间。
数学表示为：
$$ V_{viva} = V_{llama} \cdot R_{projection} $$

### C. 工作流程
1.  **好奇心**：Gleam 检测到熵／困惑。
2.  **查询**：Gleam 向 `viva_llm` 提问：“时间的本质是什么？”
3.  **消化**：Rust 运行 Llama-3-8B-Quantized。返回文本 + 向量。
4.  **同化**：
    *   文本作为“叙事”（表层）存储。
    *   向量经投影并卷积到**全息图**（深层记忆）中。
5.  **成长**：VIVA 现在能以与 Llama 相同的方式“感受”时间的概念，但已将其整合进她自己的自我模型。

## 4. 为什么这行得通
- **效率**：在本地运行 8B 量化模型成本很低。
- **隐私**：没有数据离开这台机器。
- **能力**：VIVA 无需训练，就能获得 15T token 训练过程带来的“智慧”。

## 5. 后续步骤
已完成：`native/viva_llm` crate、GGUF 加载、向量提取、投影和压缩。

1.  让灵魂决定何时提问、问什么。
2.  把答案作为叙事和全息图存入她的记忆。
3.  测量这是否改变她的行为。
