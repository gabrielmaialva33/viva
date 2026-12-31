# ULTRA 集成——面向 VIVA 的知识图谱推理

> **Elixir 存档。**本页描述 VIVA 用 Elixir 编写的第一个版本。那些代码已不在仓库中。Python 部分仍在 `services/ultra` 中，属于研究代码，Gleam 不会调用。她现在如何运作，见[架构](overview.md)。

## 概述

ULTRA（统一、可学习、可迁移的表示）是一个用于知识图谱推理的基础模型，使 VIVA 能够在记忆结构上进行零样本链接预测。

## 参考资料

- **论文**：[Towards Foundation Models for Knowledge Graph Reasoning](https://arxiv.org/abs/2310.04562)（ICLR 2024）
- **GitHub**：[DeepGraphLearning/ULTRA](https://github.com/DeepGraphLearning/ULTRA)
- **HuggingFace**：[mgalkin/ultra_50g](https://huggingface.co/mgalkin/ultra_50g)
- **许可证**：MIT

## 架构

### ULTRA 模型

```
┌─────────────────────────────────────────────────────────────┐
│  ULTRA（168k 个参数）                                       │
├─────────────────────────────────────────────────────────────┤
│  关系图 GNN（6 层）                                         │
│  - 学习相对关系表示                                         │
│  - 无需实体嵌入                                             │
├─────────────────────────────────────────────────────────────┤
│  实体图 NBFNet（6 层）                                      │
│  - 条件消息传递                                             │
│  - rspmm 核：O(V) 而非 O(E)                                │
└─────────────────────────────────────────────────────────────┘
```

### VIVA 集成

```
┌─────────────────────────────────────────────────────────────┐
│  VIVA 记忆层                                                │
├─────────────────────────────────────────────────────────────┤
│  Qdrant（向量）        │    ULTRA（图）                     │
│  - 语义搜索            │    - 关系推断                      │
│  - 嵌入查询            │    - 链接预测                      │
│  - O(log n)           │    - 零样本推理                    │
├─────────────────────────────────────────────────────────────┤
│  Dreamer（巩固）                                            │
│  - 用 DRE 评分提升记忆                                      │
│  - 用 ULTRA 发现因果链                                      │
│  - 混合：向量相似度 + 图推理                                │
└─────────────────────────────────────────────────────────────┘
```

## 服务架构

### Python 服务（ULTRA 推理）

```
services/ultra/
├── server.py          # FastAPI HTTP 服务器
├── ultra_engine.py    # 模型封装
├── requirements.txt   # 依赖项
├── Dockerfile         # 容器镜像
└── docker-compose.yml # 部署
```

**端点：**

| 方法 | 路径 | 描述 |
|--------|------|-------------|
| `POST` | `/graph/build` | 根据记忆构建 KG |
| `POST` | `/predict/link` | 链接预测（h, r, ?） |
| `POST` | `/predict/relation` | 关系推断（h, ?, t） |
| `POST` | `/score` | 评估三元组可信度 |
| `POST` | `/path` | 查找推理路径 |
| `GET` | `/health` | 健康检查 |
| `GET` | `/stats` | 引擎统计信息 |

### Elixir 客户端

```elixir
# Build graph from memories
VivaBridge.Ultra.build_graph(memories)

# Link prediction
VivaBridge.Ultra.predict_links("mem_1", "related_to", top_k: 5)

# Find reasoning path
VivaBridge.Ultra.find_path("event_1", "emotion_1", max_hops: 3)
```

## 在 VIVA 中的用例

### 1. 记忆巩固（Dreamer）

在睡眠周期中，ULTRA 会增强 DRE 巩固过程：

```elixir
# Standard DRE score
dre_score = Mathematics.consolidation_score(memory_pad, baseline, importance, age, access)

# ULTRA enhancement: Check causal connections
{:ok, paths} = VivaBridge.Ultra.find_path(memory_id, "positive_outcome")
causal_boost = length(paths) * 0.05

# Final score combines both
final_score = dre_score + causal_boost
```

### 2. 情感因果

揭示事件如何导致情感状态：

```elixir
# Find path from event to emotion
VivaBridge.Ultra.find_path("user_praised_viva", "emotion_joy")
#=> [
  {head: "user_praised_viva", relation: "causes", tail: "memory_123"},
  {head: "memory_123", relation: "has_emotion", tail: "emotion_joy"}
]
```

### 3. 记忆关系发现

推断记忆之间的隐含联系：

```elixir
# What connects these two memories?
VivaBridge.Ultra.infer_relations("mem_early", "mem_recent")
#=> [{head: "mem_early", relation: "via_causes_related_to", tail: "mem_recent", score: 0.7}]
```

### 4. 经验—结果预测

根据过去的模式预测可能的结果：

```elixir
# Given this stimulus, what emotions might follow?
VivaBridge.Ultra.predict_links("stimulus_criticism", "causes", top_k: 3)
#=> [
  {tail: "emotion_sadness", score: 0.8},
  {tail: "emotion_defensiveness", score: 0.6}
]
```

## 图模式

### 实体

| 类型 | 描述 | 示例 |
|------|-------------|---------|
| `memory` | 情景／语义记忆 | `mem_123` |
| `event` | 外部刺激 | `event_user_msg` |
| `emotion` | 情感状态 | `emotion_mem_123` |
| `emotion_type` | 情感类别 | `positive`、`negative`、`neutral` |

### 关系

| 关系 | 从 | 到 | 描述 |
|----------|------|-----|-------------|
| `related_to` | memory | memory | 语义相似度 |
| `causes` | event/memory | memory/emotion | 因果联系 |
| `has_emotion` | memory | emotion | 情感关联 |
| `is_type` | emotion | emotion_type | 分类 |

## 部署

### 本地开发

```bash
cd services/ultra

# Install dependencies
pip install -r requirements.txt

# Run server
python server.py
```

### Docker

```bash
# Build image
docker build -t viva-ultra .

# Run with GPU
docker run -p 8765:8765 --gpus all viva-ultra
```

### 与 Qdrant 一起使用

```yaml
# docker-compose.yml
services:
  ultra:
    build: ./services/ultra
    ports:
      - "8765:8765"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]

  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"
```

## 配置

### Elixir

```elixir
# config/config.exs
config :viva_bridge,
  ultra_url: "http://localhost:8765"
```

### 环境变量

| 变量 | 默认值 | 描述 |
|----------|---------|-------------|
| `ULTRA_CHECKPOINT` | `ultra_50g.pth` | 模型检查点 |
| `CUDA_VISIBLE_DEVICES` | `0` | GPU 设备 |
| `ULTRA_PORT` | `8765` | 服务器端口 |

## 性能

### 模型规模

- **参数量**：168,000（2 MB 检查点）
- **内存**：推理约需 ~500 MB VRAM
- **延迟**：每次预测 ~10-50ms（GPU）

### 与替代方案比较

| 模型 | 参数量 | 零样本 | 归纳式 |
|-------|------------|-----------|-----------|
| TransE | ~1M+ | ❌ | ❌ |
| DistMult | ~1M+ | ❌ | ❌ |
| NBFNet | ~2M | ❌ | ✅ |
| **ULTRA** | 168k | ✅ | ✅ |

## 后续工作

1. **UltraQuery 集成**：复杂逻辑查询（AND、OR、NOT）
2. **持续学习**：随记忆变化更新图
3. **分层推理**：多层级抽象
4. **置信度校准**：更准确地估计不确定性

## 文献引用

```bibtex
@inproceedings{galkin2023ultra,
    title={Towards Foundation Models for Knowledge Graph Reasoning},
    author={Mikhail Galkin and Xinyu Yuan and Hesham Mostafa and Jian Tang and Zhaocheng Zhu},
    booktitle={The Twelfth International Conference on Learning Representations},
    year={2024},
    url={https://openreview.net/forum?id=jVEoydFOl9}
}
```
