# Module ablation

Date: 2026-12-31 · Code: `e1b6183` · Command: [`run.sh`](run.sh) · Criteria: [none fixed before the run](prereg.md)

Which modules change what a soul does, and do they produce anything together
that they do not produce alone? Raw output: [`module_ablation.csv`](module_ablation.csv).

```bash
gleam run -- modules --seeds=20 --seconds=1800 --souls=8 --first-seed=1
```

Since `eda7a18` the command also prints `late_hostile_share` and orders the rows differently. Of the 331 stored
rows, 330 come out unchanged; the survival of `MBRC` differs by 0.00001, from the order of a floating-point sum.

<!-- live: module-ablation -->

## Design

- 2^4 factorial over memory (M), body (B), resonance (R) and cusp (C). All off is a plain
  Ornstein-Uhlenbeck affect model.
- 20 seeds, 8 souls, 30 simulated minutes at 10 Hz, noise sigma 0.05. Every condition uses the same random
  streams, so effects are paired. The seed is the unit of analysis. Pilot seeds were not reused.
- **Field:** four places, safe or hostile, with or without food. A soul leaves only because its pleasure is below
  its own running average. No module is consulted by the decision.
- **Trauma:** three `NearDeath` blows, compared with a twin that has the same noise and no blows.
- **Control (`MBRC*`):** the whole soul with memories, but every place looks the same.
- There are 150 factorial contrasts, so only |t| > 4 is treated as an effect.

## Results

| | OU only | Whole soul | Whole soul, place-blind |
|---|---|---|---|
| Time in hostile places | 32.8% | 22.5% | 29.3% |
| Harms per hour | 59.0 | 43.7 | 55.0 |
| Left a hostile place before being hurt | 49.7% | 53.2% | 46.6% |
| Share of the period survived | 75.5% | 83.9% | 83.3% |
| Seconds to recover from trauma | 60 | 699 | 699 |

Main effects (mean of on minus off, with standard error):

| Module | Effect |
|---|---|
| Memory | Hostile time -7.3 ± 0.3 points, harms -11.7 ± 0.7 per hour. Trauma lasts 642 ± 23 s longer, and returning to the place hurts again. |
| Body | Mood +0.102 ± 0.003, hostile time -3.1 ± 0.4 points. |
| Cusp | Survival +9.6 ± 0.9 points, lasting harm of trauma -0.015 ± 0.001. |
| Resonance | No behavioural effect. Contagion of 0.0002 in pleasure is measurable and negligible. |

The place-blind control loses the benefit of memory (hostile time 6.8 ± 0.6 points higher), so souls avoid
places because they remember them, not because the past changed their mood in general.

## What this does not show

- **No emergence.** No interaction passed the threshold on any field outcome: here the modules add up, they do not
  combine. The closest is memory with cusp on survival (+2.3 ± 0.7 points, t = 3.2). Interactions that passed are
  all in the trauma protocol and small.
- Memory lowers survival by 5.7 ± 2.0 points (t = -2.9). It is below the threshold, but it is a warning: fewer
  harms did not mean longer lives.
- Part of the cusp result is built in: it flips pleasure near -0.6 and despair kills at -0.7.
- One world, one decision rule and one parameter set. Narrative, imprinting, self-model, HRR and RVQ glyphs are not
  tested because they do not feed emotion.
