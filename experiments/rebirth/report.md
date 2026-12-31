# Rebirth: does a remembered life help the next one?

Date: 2026-12-31 · Code: `568b13c` · Command: [`run.sh`](run.sh) · Criteria: [`prereg.md`](prereg.md)

Until now a soul was reborn with the last feeling of its previous life and an empty memory.
Raw output: [`lives.csv`](lives.csv).

```bash
gleam run -- lives --seeds=160 --first-seed=301   # about a minute on 24 cores
```

<!-- live: rebirth -->

## Mechanism

- The 32 strongest memories pass to the next life (`VivaConfig.legacy`, 0 gives an empty past).
- They keep their age. Birth is time zero for the new life, so they are dated before it and old wounds do not
  reopen.
- What was learned about the safety of each place passes too ([healing](../healing/report.md)). Otherwise she would
  inherit the fear without the healing.
- Only memories made in a life reach the collective when it ends. An inherited one was already shared.
- Total karma still starts from the seed of the new life, so inherited memories do not affect liberation.

## Experiment

160 unused seeds, 8 souls, a first life of 30 simulated minutes that is the same in every arm, then 30 more
minutes with or without the inheritance. Souls that die in the second part are reborn at once. In the *swapped*
world the safe and the hostile places trade roles at rebirth, so everything she remembers is wrong. The criteria
were written down before the run and no constant was changed after it.

| Criterion | Effect of the inheritance | |
|---|---|---|
| Same world: less time in hostile places in the first 10 minutes, t < -4 | -3.7 ± 0.3 points, t = -11.4 | pass |
| Same world: fewer harms in the first 10 minutes, t < -4 | -6.1 ± 0.6 per hour, t = -9.9 | pass |
| No death spiral: added deaths per soul-hour below 0.15 (95% bound) | 0.148 (same), 0.119 (swapped) | pass, barely |
| Swapped world: added hostile time in the last 15 minutes below 2 points (95% bound) | 1.5 ± 0.3, bound 2.2 | **fail** |

| | Same world, empty past | Same world, inherited | Swapped, empty past | Swapped, inherited |
|---|---|---|---|---|
| Hostile time, first 10 minutes | 19.9% | 16.2% | 19.6% | 29.9% |
| Hostile time, last 15 minutes | 25.5% | 24.8% | 25.3% | 26.8% |
| Harms per hour | 40.9 | 37.8 | 40.7 | 49.2 |
| Deaths per soul-hour | 0.89 | 0.95 | 0.88 | 0.90 |

## Reading

- The past helps when the world is still the one she remembers, mostly at the start of the new life.
- When the world has changed it costs about three times what it saves: the wrong places feel like home. Most of
  the error is unlearned within the life, not all of it.
- No death spiral was seen. Deaths did not change measurably, but an increase of up to about 0.15 per soul-hour
  (17%) cannot be excluded.
- A full swap is the worst case, not a typical one.
- In a pilot of 4 seeds, 8 memories did almost nothing and 128 were not clearly better than 32.
- The harness checks for death once per second, the supervisor on every tick, so it misses some very short crises.
  This is the same in every arm.
