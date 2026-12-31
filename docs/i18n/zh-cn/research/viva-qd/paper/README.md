# VIVA-QD 论文

本目录包含一份未发表草稿的各个章节。草稿于 2026 年 12 月根据可以重新运行的测量重写；[第 4.5 节](experiments.md#45-撤回的说法)列出了撤回的内容。

## 章节

| 文件 | 章节 |
|------|---------|
| [abstract.md](abstract.md) | 摘要 |
| [introduction.md](introduction.md) | 1. 引言 |
| [related_work.md](related_work.md) | 2. 相关工作 |
| [methodology.md](methodology.md) | 3. 方法 |
| [experiments.md](experiments.md) | 4. 实验 |
| [conclusion.md](conclusion.md) | 5. 讨论与结论 |

## 每个数字的来源

| 数字 | 章节 | 数据 |
|--------|---------|------|
| 固定网络、NES 和随机搜索 | 4.2 | [fixed_net.csv](../../../../../research/viva-qd/reproduce/fixed_net.csv) |
| NEAT | 4.3 | [neat.csv](../../../../../research/viva-qd/reproduce/neat.csv) |
| 每秒回合数 | 4.4 | [throughput.csv](../../../../../research/viva-qd/reproduce/throughput.csv) |

[run.sh](../../../../../research/viva-qd/reproduce/run.sh) 生成这三个文件。

## 生成 PDF

```bash
pandoc abstract.md introduction.md related_work.md methodology.md \
       experiments.md conclusion.md -o viva_qd.pdf
```

## 投稿之前

- 用多个种子运行 NEAT 训练器，并以随机搜索作为基线
- 在报告任何 GPU 数字之前，先把 CUDA 内核与 CPU 物理进行比较
- 根据 CSV 文件添加图

## 作者

Gabriel Maia
独立研究者
巴西圣保罗州卡庞博尼图

论文相关问题：https://github.com/gabrielmaialva33/viva/issues
