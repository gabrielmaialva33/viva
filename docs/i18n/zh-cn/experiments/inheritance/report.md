# 继承：过去是谁的，重要吗？

日期：2026-12-31 · 代码：`ae57afb` · 命令：[`run.sh`](../../../../../experiments/inheritance/run.sh) · 判定标准：[`prereg.md`](prereg.md)

[对上一世的记忆会帮助下一世](../rebirth/report.md)。在这里，她重生时带着自己的过去、另一个灵魂的过去，或去掉其中一部分的
对照。

```bash
experiments/inheritance/run.sh 110000             # one of the 90 shards, about 15 s on 24 cores
uv run experiments/inheritance/verify.py          # checks the data and recomputes the statistics
```

## 主要发现

**继承来的过去，其作用由与地点相连的情绪记忆承载；平均而言，这些记忆属于谁并不重要。** 在两个世界中，她自己的过去与另一个
灵魂的过去在半个百分点之内等效，符合判定标准的要求。

| 前 10 分钟的敌对时间 | other 减 own | 90% 区间 | 界值 | |
|---|---|---|---|---|
| 同一世界 | +0.107 个百分点 | +0.008 至 +0.205 | ±0.5 | 通过 |
| 对调世界 | -0.032 个百分点 | -0.211 至 +0.146 | ±0.5 | 通过 |

半个百分点等于十分钟里的三秒。

这支持一种有限的解读：就这一行为而言，在本性相同的灵魂之间，所继承的东西相当于可以转移的、对世界的了解。它既不能证明，
也不能否定两世之间的主观延续。

## 五个实验臂

前十分钟处于敌对地点的时间比例，2880 个种子的平均值 ± 标准误。在*对调*世界中，安全地点与敌对地点在重生时互换角色。

| 实验臂 | 她继承什么 | 同一世界 | 对调世界 |
|---|---|---|---|
| `empty` | 什么都没有 | 19.81% ± 0.08 | 19.73% ± 0.08 |
| `own` | 她的记忆，以及她对每个地点的了解 | 16.13% ± 0.07 | 30.15% ± 0.12 |
| `other` | 同上，但来自同组的另一个灵魂 | 16.23% ± 0.07 | 30.11% ± 0.11 |
| `shuffled` | 她自己的，但记忆的地点被打乱 | 19.12% ± 0.08 | 22.35% ± 0.09 |
| `places` | 她对每个地点的了解，不含记忆 | 19.81% ± 0.08 | 19.73% ± 0.08 |

按种子配对，相对于 `empty` 的差异（百分点）：

| 实验臂 | 同一世界 | 对调世界 |
|---|---|---|
| `own` | -3.69 ± 0.07 | +10.42 ± 0.11 |
| `other` | -3.58 ± 0.07 | +10.39 ± 0.11 |
| `shuffled` | -0.69 ± 0.07 | +2.62 ± 0.08 |
| `places` | +0.002 ± 0.005 | +0.004 ± 0.004 |

只有 `other` 减 `own` 设有判定标准。这两个表格是描述性的。

## 为什么这样解读

- **检验有能力看到差异。** 继承来的过去使这一指标在一个世界中变化 3.7 个百分点，在另一个世界中变化 10.4 个，是界值的许多倍。
  两个毫无作用的实验臂也会等效，而这两个作用很大。
- **记忆与地点的联系承载了大部分作用。** 打乱地点后，同一世界中的作用减少 81%，对调世界中减少 75%。有所剩余并不奇怪：
  44% 的记忆在打乱后得到的地点与原来相同。
- **对地点的了解单独不起作用。** 它的作用是抑制痛苦的记忆，没有记忆就无从作用。
- **它是信息，而不是好处。** 当世界与记忆相符时，同一份过去有帮助；当世界改变时，它会误导。

## 局限

- **平均等效，而不是每组都等效。** 在单个种子中，`own` 与 `other` 通常相差 2.5 个百分点（同一世界）和 4.6 个（对调），
  方向不定。这些差异相互抵消。
- 所有灵魂的本性相同，设计中也没有任何因素使过去更适合它的主人。性情不同的灵魂可能需要自己的过去。本实验无法判断。
- `other` 不是一张与个人无关的地图。它是同组、同一世界、同一起点的另一个灵魂的过去，带着那个灵魂的痛苦和经历。没有测试
  来自不同世界的过去。
- 该指标是第一次重生之后前 600 秒内的一种行为，包括其间发生的重生。它不涉及生存、福祉或身份。
- 过去在第一世结束时冻结，此后每次死亡都再次交付同一份。在应用程序中，每一世都会为它增添内容。

## 执行情况

- 2880 个未用过的种子，每个 8 个灵魂：第一世为 30 分钟模拟时间，然后在每个实验臂和世界中再过 30 分钟，每次死亡都经过
  bardo 和 Creator。
- 判定标准固定于 17:06:18，第一个种子于 17:06:40 运行。标准于 17:09:39 提交（`30c635b`），GitHub 于 17:09:50 收到，
  当时 94 个分片中有 15 个已完成。最后一个于 17:25:59 结束。因此 git 能证明标准早于运行结束。至于早于运行开始，则依赖本地
  时钟和哈希值（[`ORDER.txt`](../../../../../experiments/inheritance/confirmatory/ORDER.txt)）。
- 选择界值时，探索性运行已经显示 `own` 与 `other` 之间有微小差异。预注册中已说明这一点。
- 仅用 CPU，两个节点使用相同的文件。没有分片崩溃。在两个节点上都运行的四个分片给出相同的字节。
- [`merge.py`](../../../../../experiments/inheritance/confirmatory/merge.py) 起初拒绝了数据：它要求每个实验臂的指标相同，而 `shuffled` 多一个。在读取任何
  结果之前已修正。数据没有改变。
- 预注册把网络和台球列为本仓库的 GPU 代码。此外还有全息向量。它们都不在本实验的路径上
  （[`backend.txt`](../../../../../experiments/inheritance/confirmatory/backend.txt)）。
- 另一个模型 GPT-6.3 Astra 在查看摘要之前用自己的代码重做了分析，得到相同的区间
  （[`audit/`](../../../../../experiments/inheritance/audit/findings.txt)）。上述若干局限由它提出。

## 文件

| 文件 | 内容 |
|---|---|
| [`confirmatory/seeds.csv`](../../../../../experiments/inheritance/confirmatory/seeds.csv) | 原始数值：2880 个种子，293,760 行 |
| [`confirmatory/summary.csv`](../../../../../experiments/inheritance/confirmatory/summary.csv) | 平均值、对比和两次等效检验，由 [`analyze.escript`](../../../../../experiments/inheritance/analyze.escript) 生成 |
| [`confirmatory/plan.csv`](../../../../../experiments/inheritance/confirmatory/plan.csv)、[`shards.csv`](../../../../../experiments/inheritance/confirmatory/shards.csv) | 每个节点的种子：计划与实际运行，含时间和 SHA-256 |
| [`confirmatory/ORDER.txt`](../../../../../experiments/inheritance/confirmatory/ORDER.txt) | 判定标准何时固定，每个分片何时开始 |
| [`confirmatory/MANIFEST`](../../../../../experiments/inheritance/confirmatory/MANIFEST)、[`environment.txt`](../../../../../experiments/inheritance/confirmatory/environment.txt) | 两个节点上运行的文件，以及节点信息 |
| [`confirmatory/bundle.sh`](../../../../../experiments/inheritance/confirmatory/bundle.sh)、[`node.sh`](../../../../../experiments/inheritance/confirmatory/node.sh)、[`shard.sh`](../../../../../experiments/inheritance/confirmatory/shard.sh) | 重建该文件夹并从中运行分片 |
| [`verify.py`](../../../../../experiments/inheritance/verify.py)、[`power.py`](../../../../../experiments/inheritance/power.py) | 检查整个数据包和样本量 |
| [`exploratory/`](../../../../../experiments/inheritance/exploratory/NOTES.txt) | 此前的运行，没有判定标准：原始数值、摘要和命令 |
