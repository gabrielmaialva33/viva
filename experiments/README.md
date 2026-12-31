# Experiments

One self-contained folder per experiment. Negative results stay in the report.

| Experiment | Date | Criteria fixed before the run |
|---|---|---|
| [Module ablation](module-ablation/report.md) | 2026-12-31 | [no](module-ablation/prereg.md) |
| [Healing](healing/report.md) | 2026-12-31 | [yes](healing/prereg.md) |
| [Rebirth](rebirth/report.md) | 2026-12-31 | [yes](rebirth/prereg.md) |
| [Inheritance](inheritance/report.md) | 2026-12-31 | [yes](inheritance/prereg.md) |

Each folder has:

- `prereg.md`: the criteria and when they were fixed. If there were none, it says so.
- `report.md`: date, design, results and limits.
- `run.sh`: the exact command. It prints the CSV to stdout and overwrites nothing.
- The raw CSV that the report describes.

To check a result, from the repository root:

```bash
experiments/healing/run.sh | diff - experiments/healing/healing.csv
```

In a new experiment, commit `prereg.md` before the confirmatory run, so that git proves the order.
