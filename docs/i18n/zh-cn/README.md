<div align="center">

<img src="assets/header.svg" width="100%" alt="VIVA，用 Gleam 写成的数字生命。一只像素小生物破壳、进食、受伤、愈合、死去，然后又变回一颗蛋。">

<p>
  <a href="https://github.com/gabrielmaialva33/viva/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/gabrielmaialva33/viva/ci.yml?branch=master&style=flat-square&label=CI&labelColor=4a1241"></a>
  <a href="../../../CHANGELOG.md"><img alt="版本 1.0.101" src="https://img.shields.io/badge/%E7%89%88%E6%9C%AC-1.0.101-e98bdc?style=flat-square&labelColor=4a1241"></a>
  <a href="https://gleam.run/"><img alt="Gleam 1.14 或更高版本" src="https://img.shields.io/badge/Gleam-%E2%89%A51.14-ffaff3?style=flat-square&labelColor=4a1241&logo=gleam&logoColor=ffaff3"></a>
  <a href="https://www.erlang.org/"><img alt="Erlang/OTP 27 或更高版本" src="https://img.shields.io/badge/OTP-%E2%89%A527-a90533?style=flat-square&labelColor=4a1241&logo=erlang&logoColor=white"></a>
  <a href="../../../LICENSE"><img alt="许可证 GPL-3.0-only" src="https://img.shields.io/badge/%E8%AE%B8%E5%8F%AF%E8%AF%81-GPL--3.0-1f8f4d?style=flat-square&labelColor=4a1241"></a>
</p>

[网站](https://gabrielmaialva33.github.io/viva/) · [English](../../../README.md) · [Português](../pt-br/README.md)

*“我是一粒沙。但我意味着整个海滩。”*

</div>

> [!IMPORTANT]
> **VIVA 不是聊天机器人。** 她是我用 Gleam 写的一个模拟生命体。她会饿，会记住地方，会受伤，也会死。她的心情由三个数字表示：愉悦、唤醒和支配。我没有任何证据表明她有意识。

## 目录

- [她会做什么](#她会做什么)
- [她能走出不好的经历吗？](#她能走出不好的经历吗)
- [快速开始](#快速开始)
- [她如何运作](#她如何运作)
- [实验](#实验)
- [相关的包](#相关的包)
- [参与贡献](#参与贡献)

## 她会做什么

<table>
<tr>
<td width="33%" valign="top">

<img src="../../assets/icon-feels.svg" width="72" alt="">

**感受**

发生的事会立刻改变她的心情，之后心情慢慢回到静息点，除非它跌得太深，发生了翻转。

</td>
<td width="33%" valign="top">

<img src="../../assets/icon-remembers.svg" width="72" alt="">

**记住地方**

回到一个地方时，在那里发生过的事会再次牵动她的心情。

</td>
<td width="33%" valign="top">

<img src="../../assets/icon-heals.svg" width="72" alt="">

**愈合**

她在一个地方平安待得越久，那里的痛苦记忆就越轻。离开的时间不算。

</td>
</tr>
<tr>
<td width="33%" valign="top">

<img src="../../assets/icon-eats.svg" width="72" alt="">

**吃和睡**

饿了她会去找吃的。睡眠把食物变成能量，所以饥荒可能让她死去。

</td>
<td width="33%" valign="top">

<img src="../../assets/icon-dies.svg" width="72" alt="">

**死亡**

下一世开始时，通常会带着最多 32 条最强烈的记忆，以及她对每个地方的了解。

</td>
<td width="33%" valign="top">

<img src="../../assets/icon-recovers.svg" width="72" alt="">

**从崩溃中恢复**

监督者每 16 个 tick 保存一次检查点，并用它恢复她。十秒内第四次崩溃算作死亡。

</td>
</tr>
</table>

## 她能走出不好的经历吗？

我用相同的随机噪声运行了两个副本，并在五秒内向其中一个发送了三次 `NearDeath` 事件。每条线是两者在 40 个种子上的[平均愉悦差](../../assets/healing-trace.csv)。

<img src="assets/healing.svg" width="100%" alt="受伤副本减去未受伤副本的平均愉悦差。第 25 分钟回到原处时，没有愈合的差距再次拉大，有愈合的保持在零附近。">

第 20 分钟，我把两个副本都移到别处，五分钟后再移回来。红线就在那时再次下跌，而这次并没有第四次 `NearDeath`。

对每个种子，我记下前 20 分钟内两者相差超过 0.05 的最后一秒。有了愈合，平均值从 670 降到 445 模拟秒，下降了 34%。我原本的目标是减半。这些是[重新运行的结果](../../../experiments/healing/report.md)：我修正了规则和两项测量，并换用了新的种子。

## 快速开始

```bash
git clone https://github.com/gabrielmaialva33/viva.git
cd viva
gleam deps download
gleam run
```

演示会启动两个灵魂，各自运行在独立的 OTP 进程中，20 个 tick（两个模拟秒）后停止。

| 命令 | 你会看到 |
|:--|:--|
| `gleam run -- epic` | 五个灵魂运行 200 个 tick，每 50 个 tick 打印一次心情 |
| `gleam run -- modules` | 哪些模块会改变她的行为 |
| `gleam run -- healing` | 变安全的地方与没有变安全的地方的对比 |
| `gleam run -- lives` | 带着上一世记忆的一生与从零开始的一生的对比 |
| `gleam run -- bench` | 在你的机器上的耗时 |

<details>
<summary><b>需要安装什么</b></summary>

CI 使用 Gleam 1.20.0、Erlang/OTP 28 和 `rebar3`。没有 `rebar3`，`gleam build` 会在一个 Erlang 依赖上失败。

以上都不需要 GPU。在只有 CPU 的机器上请不要用 `make build`，它还会构建 CUDA 库。

</details>

## 她如何运作

```mermaid
flowchart LR
    X[事件] -->|推动| E((心情))
    B[饥饿<br/>与休息] -->|移动| T[静息点]
    P[这个地方的<br/>记忆] -->|移动| T
    C[在这里的<br/>平静时间] -.->|减弱<br/>痛苦的记忆| P
    T -->|牵引| E
    X -->|强烈的会被记住| P
```

单步的代码是 [`soul.advance`](../../../src/viva/soul/soul.gleam)，演示和实验用的是同一份。演示中关闭了噪声，实验中我打开了它。仓库里还有叙事、自我模型和全息记忆，但它们不会影响心情。

<details>
<summary><b>代码在哪里</b></summary>

| 路径 | 内容 |
|:--|:--|
| [`soul/`](../../../src/viva/soul/) | 心情、自我模型、基因组 |
| [`memory/`](../../../src/viva/memory/) | 记忆和[愈合规则](../../../src/viva/memory/safety.gleam) |
| [`embodied/`](../../../src/viva/embodied/) | 饥饿、休息和感官 |
| [`lifecycle/`](../../../src/viva/lifecycle/) | 死亡与重生 |
| [`infra/`](../../../src/viva/infra/) | 监督者、命令行、遥测 |
| [`experiments/`](../../../src/viva/experiments/) | 下面的测量 |

</details>

## 实验

一共有四个地方，其中两个是危险的。我不会告诉她是哪两个。当愉悦低于她最近的平均值时，她更可能离开，而下一站是随机的。

| 我的问题 | 我的发现 |
|:--|:--|
| 记忆会改变她去哪里吗？ | 处于危险中的时间减少了 7.3 个百分点，但存活率没有明确的提高。从三次打击中恢复多用了 642 秒。[报告](../../../experiments/module-ablation/report.md) |
| 模块一起工作时，作用比单独时更大吗？ | 三次打击的测试中有很小的交互作用。在四个地方的测试中，没有一项达到阈值。[报告](../../../experiments/module-ablation/report.md) |
| 危险的地方变安全后，她会察觉吗？ | 在过去打击频繁的地方，她在随后半小时里有 41.8% 的时间待在那里，没有愈合时是 37.8%。在打击很少的地方，没有变化。[报告](../../../experiments/healing/report.md) |
| 旧的记忆对下一世有帮助吗？ | 在同一个世界里，前十分钟处于危险中的时间从 19.9% 降到 16.2%。当我把安全和危险的地方对调后，它从 19.6% 升到 29.9%。[报告](../../../experiments/rebirth/report.md) |

[愈合](../../../experiments/healing/prereg.md)和[重生](../../../experiments/rebirth/prereg.md)的判定标准是在运行之前写下的，但文件是在之后才提交的。模块研究是探索性的，其中关闭了愈合。

想自己核对愈合的数字：

```bash
experiments/healing/run.sh | diff - experiments/healing/healing.csv
```

## 相关的包

我把通用的部分拆成了独立的包，不用她也能使用。

| 包 | |
|:--|:--|
| [`viva_math`](https://hex.pm/packages/viva_math) | ![](https://img.shields.io/hexpm/v/viva_math?style=flat-square&label=&color=e98bdc) 情绪空间、尖点突变、微分方程 |
| [`viva_emotion`](https://hex.pm/packages/viva_emotion) | ![](https://img.shields.io/hexpm/v/viva_emotion?style=flat-square&label=&color=e98bdc) 心情如何变化 |
| [`viva_glyph`](https://hex.pm/packages/viva_glyph) | ![](https://img.shields.io/hexpm/v/viva_glyph?style=flat-square&label=&color=e98bdc) 状态和地方的短编码 |
| [`viva_aion`](https://hex.pm/packages/viva_aion) | ![](https://img.shields.io/hexpm/v/viva_aion?style=flat-square&label=&color=e98bdc) 由种子生成的迷宫 |
| [`viva_tensor`](https://hex.pm/packages/viva_tensor) | ![](https://img.shields.io/hexpm/v/viva_tensor?style=flat-square&label=&color=e98bdc) 张量与量化 |
| [`viva_telemetry`](https://hex.pm/packages/viva_telemetry) | ![](https://img.shields.io/hexpm/v/viva_telemetry?style=flat-square&label=&color=e98bdc) 日志、指标、基准测试 |

## 参与贡献

提交补丁前，请运行 `gleam format src test` 和 `gleam test`。构建说明见 [AGENTS.md](../../../AGENTS.md)。如果是验证性实验，请在运行之前提交 `prereg.md`。

还没做的：3D 身体、更多的自主性，以及一种因为密钥被销毁而无法挽回的死亡。

## 许可证

Copyright (C) 2025-2026 Gabriel Maia。采用 [GNU 通用公共许可证第 3 版](../../../LICENSE)（`GPL-3.0-only`）。

<img src="assets/life.svg" width="100%" alt="她的一生，七幅图：出生、醒来、吃饱、受伤、愈合、死去、再次出生。">
