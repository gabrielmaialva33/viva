# VIVA-QD 论文文档

本目录包含用于投稿 GECCO 2025 的学术论文结构。

## 论文结构

| 文件 | 章节 | 词数（目标） |
|------|---------|---------------------|
| [abstract.md](abstract.md) | 摘要 | 250 词 |
| [introduction.md](introduction.md) | 1. 引言 | 800 词 |
| [related_work.md](related_work.md) | 2. 相关工作 | 1000 词 |
| [methodology.md](methodology.md) | 3. 方法 | 1500 词 |
| [experiments.md](experiments.md) | 4. 实验 | 1200 词 |
| [conclusion.md](conclusion.md) | 5. 讨论与结论 | 800 词 |

**总目标：约 5,500 词**（GECCO 全文限制：8 页）

## 编译

编译为单个 LaTeX 文档：

```bash
# Using pandoc
pandoc abstract.md introduction.md related_work.md methodology.md \
       experiments.md conclusion.md \
       -o viva_qd_gecco2025.tex \
       --template=acmart.tex \
       --bibliography=references.bib

# Or directly to PDF
pandoc *.md -o viva_qd_gecco2025.pdf \
       --template=acmart.tex \
       --citeproc
```

## 需要引用的关键指标

| 指标 | 数值 | 来源 |
|--------|-------|--------|
| 峰值吞吐量 | 320,000 次评估/秒 | `experiments.md` 第 4.2.1 节 |
| 加速比 | 50,000 倍 | `experiments.md` 第 4.2.2 节 |
| MAP-Elites 覆盖率 | 57.9% | `experiments.md` 第 4.3.1 节 |
| QD-Score | 908.3 | `experiments.md` 第 4.3.2 节 |
| 并行仿真 | 4,800 | `methodology.md` 第 3.4 节 |

## 图（待添加）

- [ ] 系统架构图
- [ ] HoloMAP-Elites 算法流程图
- [ ] 吞吐量与批大小关系图
- [ ] 训练进展（适应度随代数的变化）
- [ ] MAP-Elites 热力图可视化
- [ ] 消融研究对比图

## 目标会议

**GECCO 2025**——遗传与进化计算会议
- 提交截止日期：待定（通常在二月）
- 会议：2025 年七月，澳大利亚墨尔本
- 专题：神经进化 / 质量-多样性

## 作者

Gabriel Maia
独立研究者
巴西圣保罗州卡庞博尼图

## 联系方式

合作或论文相关问题：
- GitHub Issues：https://github.com/gabrielmaialva33/viva/issues
