# 实验

每个实验都有一个独立完备的文件夹。负面结果也保留在报告中。

| 实验 | 日期 | 运行前固定的判定标准 |
|---|---|---|
| [模块消融](module-ablation/report.md) | 2026-12-31 | [否](module-ablation/prereg.md) |
| [愈合](healing/report.md) | 2026-12-31 | [是](healing/prereg.md) |
| [重生](rebirth/report.md) | 2026-12-31 | [是](rebirth/prereg.md) |
| [继承](inheritance/report.md) | 2026-12-31 | [是](inheritance/prereg.md) |

每个文件夹包含：

- `prereg.md`：判定标准及其固定时间。如果没有，文件中会明确说明。
- `report.md`：日期、设计、结果和局限。
- `run.sh`：确切命令。它将 CSV 打印到 stdout，不覆盖任何文件。
- 报告所描述的原始 CSV。

要核对某个结果，请在仓库根目录运行：

```bash
experiments/healing/run.sh | diff - experiments/healing/healing.csv
```

新实验要在验证性运行之前提交 `prereg.md`，让 git 证明两者的先后顺序。
