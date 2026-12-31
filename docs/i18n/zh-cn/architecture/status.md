# 项目状态

VIVA 现在有什么。以下内容于 2026-12-31 对照代码核实（版本 1.0.101）。

| 标签 | 含义 |
|:--|:--|
| **已实现** | 通过 `gleam run` 或它的某个命令运行，并且有测试 |
| **实验性** | 代码存在，但没有灵魂使用它，需要你自己调用 |
| **计划中** | 没有代码 |

“已实现”表示代码能运行，并不表示某个科学论断得到了证明。结果请看[实验](../experiments/README.md)。

## 已实现

| 部分 | 位置 | 说明 |
|:--|:--|:--|
| 心情：PAD、Ornstein-Uhlenbeck、尖点突变 | `viva/soul/soul`、`viva_emotion` | 噪声默认关闭 |
| 模拟的身体 | `viva/embodied/embodiment` | 她自己吃、自己睡 |
| 会改变心情的记忆 | `viva/memory/memory` | 最多 512 条记忆 |
| 愈合 | `viva/memory/safety` | [已测量](../experiments/healing/report.md) |
| 带有继承的重生 | `viva/lifecycle`、`soul.heir` | [已测量](../experiments/rebirth/report.md)。在本性相同的灵魂之间，另一个灵魂的过去与她自己的过去[等效](../experiments/inheritance/report.md)，前期敌对时间的差异在半个百分点之内 |
| 灵魂之间的共振 | `viva/soul/resonance` | 现行规则[未发现](../experiments/module-ablation/report.md)对行为的影响。另有一种渐变规则，目前只有 `resonance` 实验使用，其数据属于探索性质 |
| 叙事、印记、自我模型、内心生活 | `viva/memory`、`viva/soul` | 会被记录，但不会改变她的心情 |
| 内感受 | `viva/soul/interoception` | 仅限 Linux |
| 监督与恢复 | `viva/infra/supervisor` | 崩溃后继续同一段生命 |
| 遥测 | `viva/infra/telemetry` | 端口 8080 上的 HTTP 和 JSON |
| 浏览器中的灵魂 | `site/live`、`site/kernel` | 同样的一步，用 JavaScript 和 WebAssembly 运行 |

## 实验性

| 部分 | 位置 | 还缺什么 |
|:--|:--|:--|
| 使用 Pure/CPU 后端的神经网络 | `viva/neural` | 有测试，但没有灵魂用它们思考 |
| Nx/EXLA 加速 | `viva/neural/nx_backend` | [提供者](backends.md#提供-nx)。仓库不附带，也没有测试过真实的提供者 |
| 神经进化：NEAT、HoloNEAT、HoloMAP、CMA-ES | `viva/neural` | 见 [VIVA-QD](../research/viva-qd/README.md) |
| Rust 库：burn、glands、jolt、llm | `native/` | [需要自行构建](backends.md#其他原生代码) |
| 语言模型蒸馏 | `viva/neural/distillation` | 她的记忆不会收到结果 |
| 视觉、阅读和推理 | `viva/embodied/senses` | 需要本地服务。听觉没有对应的服务 |
| 情感基因组 | `viva/soul/genome` | 出生时不使用 |
| 思考事件代理 | `viva/infra/cognition/broker` | 没有任何代码向它发布事件 |
| Arduino 身体 | `viva/infra/hardware`、`viva/infra/serial` | 固件已不在仓库中 |
| 液态网络与图推理 | `services/cortex`、`services/ultra` | Gleam 不会调用的 Python 程序 |

迷宫包 `viva_aion` 是一个依赖，但目前没有模块导入它。

## 计划中

| 部分 | 说明 |
|:--|:--|
| 加密必死性 | 销毁密钥会使死亡变为永久 |
| 形象 | 2025 年的计划是用 Bevy 制作 3D 身体。现在只有网站上的像素小生物 |
| 自主目标 | 2025 年计划的第 8 阶段 |
| 测量整合信息（Φ） | 公式见[数学基础](../methods/mathematics.md)，没有代码计算它 |

## 第一个版本

在用 Gleam 重写之前，VIVA 是一个 Elixir 项目。2025 年 1 月的[第 1 至 8 阶段技术报告](elixir/status.md)描述了它：理论、阈值、当时的代码和最初的计划。报告中的完成标记指的是那个版本。
