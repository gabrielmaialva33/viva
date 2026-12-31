# VIVA-QD：用 Gleam 编写的质量-多样性神经进化

[![许可证：GPLv3](https://img.shields.io/badge/License-GPLv3-yellow.svg)](../../../../../LICENSE)
[![Gleam](https://img.shields.io/badge/Gleam-1.20-pink)](https://gleam.run)

VIVA-QD 进化小型神经网络来完成一项台球任务，并为每一类行为保留最好的网络。搜索用 Gleam 编写，运行在 Erlang 虚拟机上；物理仿真在原生代码中运行。

> **更正，2026 年 12 月。**本页的早期版本声称在 GPU 上每秒评估 320,000 次、加速 50,000 倍，并在 GECCO 2025 发表论文。我们没有找到这些测量的记录，也没有找到论文被接收的记录。以下结果是从 git 历史重新运行得到的。[撤回的说法列表](paper/experiments.md#45-撤回的说法)说明了每一项的问题所在。

---

## 结果

| | NEAT 训练器（QD v6） | 固定网络训练器（QD v10） | 随机搜索 |
|---|---|---|---|
| 代数 | 100 | 300 | 301 批，每批 100 个 |
| 种子数 | 1 | 10 | 10 |
| 10 x 10 网格的覆盖率 | 57% | 56.9% ± 4.0 | **80.0% ± 1.5** |
| 最佳适应度 | 80.0 | 59.5 ± 10.6 | **71.6 ± 5.6** |
| QD-Score | 2,611 | 874 ± 67 | **2,537 ± 81** |

NEAT 训练器使用不同的物理和适应度函数，因此只应比较最后两列。随机搜索使用相同的网络，回合数不多于固定网络训练器，而结果更好。

该原生调用在 CPU 上每秒评估 31,000 到 69,000 个回合，取决于批大小。我们不报告任何 GPU 结果。

---

## 仓库内容

- **论文**：[摘要](paper/abstract.md)、[引言](paper/introduction.md)、[相关工作](paper/related_work.md)、[方法](paper/methodology.md)、[实验](paper/experiments.md)和[结论](paper/conclusion.md)
- **重新运行**：一个[脚本](../../../../research/viva-qd/reproduce/run.sh)、[对旧训练器的修改](../../../../research/viva-qd/reproduce/patch.py)以及原始数字（[固定网络](../../../../research/viva-qd/reproduce/fixed_net.csv)、[NEAT](../../../../research/viva-qd/reproduce/neat.csv)、[吞吐量](../../../../research/viva-qd/reproduce/throughput.csv)）
- **代码**：`src/viva/neural/neat.gleam`（NEAT）、`src/viva/neural/holomap.gleam`（全息网格）、`src/viva/neural/glands.gleam`（GPU 卷积）和 `native/viva_burn`（批量物理）
- **技术文档**：[架构、API 与性能](../../architecture/viva-qd/README.md)

这两个训练器已于 2026 年移出主分支。脚本会从 git 历史中取出它们。

---

## 重新运行

需要 Gleam、Erlang/OTP、Rust、Python 3，以及供 `make burn` 使用的 CUDA 工具包。评估本身在 CPU 上运行。

```bash
git clone https://github.com/gabrielmaialva33/viva.git
cd viva
make burn jolt
docs/research/viva-qd/reproduce/run.sh fixed        # about a minute
docs/research/viva-qd/reproduce/run.sh throughput   # about a minute
docs/research/viva-qd/reproduce/run.sh neat         # about 15 minutes
```

---

## 引用

本文是未发表的草稿。如果你使用了代码，请引用本仓库：

```bibtex
@misc{maia2026vivaqd,
  title        = {{VIVA-QD}: Quality-Diversity Neuroevolution on {Erlang/OTP},
                  Measured Again},
  author       = {Maia, Gabriel},
  year         = {2026},
  howpublished = {\url{https://github.com/gabrielmaialva33/viva}},
  note         = {Unpublished draft}
}
```

---

## 许可证

本项目采用 GNU 通用公共许可证第 3 版（`GPL-3.0-only`）。详情见 [LICENSE](../../../../../LICENSE)。

---

## 联系方式

**Gabriel Maia**
- GitHub：[@gabrielmaialva33](https://github.com/gabrielmaialva33)
- 地点：巴西圣保罗州卡庞博尼图

如对论文或代码有疑问，请在 GitHub 上提交 issue。
