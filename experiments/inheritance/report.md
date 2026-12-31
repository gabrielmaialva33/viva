# Inheritance: does it matter whose past it is?

Date: 2026-12-31 · Code: `ae57afb` · Command: [`run.sh`](run.sh) · Criteria: [`prereg.md`](prereg.md)

[A remembered life helps the next one](../rebirth/report.md). Here she is reborn with her own past, with the past of
another soul, or with controls that take part of it away.

```bash
experiments/inheritance/run.sh 110000             # one of the 90 shards, about 15 s on 24 cores
uv run experiments/inheritance/verify.py          # checks the data and recomputes the statistics
```

## Main finding

**The effect of an inherited past is carried by emotional memories tied to places, and on average it does not matter
whose memories they are.** Her own past and another soul's are equivalent within half a percentage point, in both
worlds, as the criteria required.

| Hostile time, first 10 minutes | Other minus own | 90% interval | Margin | |
|---|---|---|---|---|
| Same world | +0.107 points | +0.008 to +0.205 | ±0.5 | pass |
| Swapped world | -0.032 points | -0.211 to +0.146 | ±0.5 | pass |

Half a point is three seconds of ten minutes.

This supports a limited reading: for this behaviour, among souls of the same nature, what is inherited works as
knowledge of the world that can be transferred. It neither proves nor refutes a subjective continuity between lives.

## The five arms

Share of the first ten minutes spent in hostile places, mean ± standard error over 2880 seeds. In the *swapped* world
the safe and the hostile places trade roles at rebirth.

| Arm | What she inherits | Same world | Swapped world |
|---|---|---|---|
| `empty` | nothing | 19.81% ± 0.08 | 19.73% ± 0.08 |
| `own` | her memories and what she learned about each place | 16.13% ± 0.07 | 30.15% ± 0.12 |
| `other` | the same, from another soul of the group | 16.23% ± 0.07 | 30.11% ± 0.11 |
| `shuffled` | her own, with the places mixed among the memories | 19.12% ± 0.08 | 22.35% ± 0.09 |
| `places` | what she learned about each place, without memories | 19.81% ± 0.08 | 19.73% ± 0.08 |

Paired by seed, in points against `empty`:

| Arm | Same world | Swapped world |
|---|---|---|
| `own` | -3.69 ± 0.07 | +10.42 ± 0.11 |
| `other` | -3.58 ± 0.07 | +10.39 ± 0.11 |
| `shuffled` | -0.69 ± 0.07 | +2.62 ± 0.08 |
| `places` | +0.002 ± 0.005 | +0.004 ± 0.004 |

Only `other` minus `own` has a criterion. These two tables are descriptive.

## Why this reading

- **The test could see a difference.** An inherited past moves this measure by 3.7 points in one world and 10.4 in the
  other, many times the margin. Two arms that do nothing would also be equivalent, and these do a lot.
- **The link between memory and place carries most of it.** Mixing the places removes 81% of the effect in the same world
  and 75% in the swapped one. What is left is not surprising: 44% of the mixed memories got a place equal to the one
  they had.
- **What was learned about places does nothing alone.** It holds back painful memories, so without memories it has
  nothing to act on.
- **It is information, not a benefit.** The same past helps when the world is as remembered and misleads when it has
  changed.

## Limits

- **Equivalent on average, not in each group.** In a single seed, `own` and `other` typically differ by 2.5 points (same)
  and 4.6 (swapped), in either direction. Those differences cancel out.
- All the souls have the same nature and nothing in the design makes a past fit its owner better. Souls with different
  temperaments could need their own. This experiment cannot tell.
- `other` is not an impersonal map. It is the past of a soul from the same group, world and starting place, with its
  pain and its history. A past from a different world was not tested.
- The measure is one behaviour in the first 600 seconds after the first passage, including the rebirths that happen in
  them. It says nothing about survival, wellbeing or identity.
- The past is frozen at the end of the first life and handed over again at every later death. In the application each
  life adds to it.

## Conduct

- 2880 unused seeds, 8 souls each: a first life of 30 simulated minutes, then 30 more in every arm and world, through
  bardo and Creator at every death.
- The criteria were fixed at 17:06:18 and the first seed ran at 17:06:40. They were committed (`30c635b`) at 17:09:39 and
  GitHub received them at 17:09:50, when 15 of the 94 shards had ended. The last one ended at 17:25:59. So git proves that
  the criteria came before the end of the run. That they came before its start rests on local clocks and hashes
  ([`ORDER.txt`](confirmatory/ORDER.txt)).
- The exploratory run had already shown a small difference between `own` and `other` when the margin was chosen. The
  preregistration says so.
- CPU only, on two nodes with the same files. No shard crashed. The four shards that ran on both gave the same bytes.
- [`merge.py`](confirmatory/merge.py) refused the data at first: it expected the same metrics in every arm, and
  `shuffled` has one more. It was corrected before any result was read. The data did not change.
- The preregistration names networks and billiards as the GPU code of this repository. It also has holographic vectors.
  None of it is on the path of this experiment ([`backend.txt`](confirmatory/backend.txt)).
- GPT-6.3 Astra, another model, repeated the analysis with its own code before seeing the summary and reached the same
  intervals ([`audit/`](audit/findings.txt)). Several of the limits above come from it.

## Files

| File | Content |
|---|---|
| [`confirmatory/seeds.csv`](confirmatory/seeds.csv) | Raw values: 2880 seeds, 293,760 rows |
| [`confirmatory/summary.csv`](confirmatory/summary.csv) | Means, contrasts and the two equivalence tests, made by [`analyze.escript`](analyze.escript) |
| [`confirmatory/plan.csv`](confirmatory/plan.csv), [`shards.csv`](confirmatory/shards.csv) | Seeds of each node as planned, and as run, with times and SHA-256 |
| [`confirmatory/ORDER.txt`](confirmatory/ORDER.txt) | When the criteria were fixed and each shard started |
| [`confirmatory/MANIFEST`](confirmatory/MANIFEST), [`environment.txt`](confirmatory/environment.txt) | The files that ran on both nodes, and the nodes |
| [`confirmatory/bundle.sh`](confirmatory/bundle.sh), [`node.sh`](confirmatory/node.sh), [`shard.sh`](confirmatory/shard.sh) | Rebuild that folder and run shards from it |
| [`verify.py`](verify.py), [`power.py`](power.py) | Check the package, and the sample size |
| [`exploratory/`](exploratory/NOTES.txt) | The earlier run, without criteria: raw values, summary and command |
