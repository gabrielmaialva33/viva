# Inheritance: preregistration

Date: 2026-12-31. Raw values: [`confirmatory/`](confirmatory/seeds.csv).

**Question.** Does it matter that an inherited past is her own? If the past of another soul works as well, what passes
from life to life is knowledge of the world, not personal continuity.

```text
Fixed 2026-12-31T17:06:18-03:00, before any of the seeds below was run.

DESIGN
Command per shard: inheritance --seeds=32 --first-seed=<first> --per-seed. Code: commit ae57afb.
2880 seeds in three blocks: 110000-110959, 210000-210959, 310000-310959. Eight souls per seed.
A first life of 1800 s, then a second one of 1800 s in every arm (empty, own, other, shuffled, places) and in two
worlds (same, swapped), through death, bardo, Creator and rebirth.
The past is taken once, at the end of the first life, and handed over again at every later death.

PRIMARY
Metric: early_hostile_share, the share of the first 600 s of the second life spent in hostile places.
Contrast: other minus own, paired by seed. The seed is the unit of analysis.
Margin: 0.005 (0.5 percentage points) on either side, in both worlds.
Test: paired TOST, Student t with n - 1 degrees of freedom, 5% for each side. It passes when the 90% interval of the
mean difference lies strictly inside (-0.005, +0.005).

DECISION
Both worlds pass: own and other are equivalent within the margin.
Only one world passes: INCONCLUSIVE. This is not equivalence, whatever the other world shows.
No world passes: INCONCLUSIVE. If the 95% interval of a world excludes zero, that difference is reported too.
Both worlds must pass, so the level needs no correction for two tests.

VALIDITY
All 2880 seeds must be present, once each, with every metric. Otherwise there is no verdict.
Repeated shards must be identical on both nodes, byte for byte. Otherwise there is no verdict.
Two arms that do nothing would also be equivalent, so own minus empty is reported next to the verdict.
Everything else in the CSV is descriptive and has no criterion.

CONDUCT
One run. No result is read before all shards are done. No seed is added or removed and no constant changes after it.
A shard that crashes is run again with the same seeds, and the crash is reported.
```

## Why this margin

Half a point is three seconds of the first ten minutes. In a hostile place a blow comes every 20 seconds on average, so
three seconds are 0.15 of a blow per soul, and a newborn takes about six in that time. A difference smaller than this
has no practical meaning for her life.

It is also strict next to what inheriting is worth: about one seventh of the 3.7 points measured, with other seeds, in
the [rebirth experiment](../rebirth/report.md).

Gabriel set the margin. An [exploratory run](exploratory/NOTES.txt) had already been reported, including the difference
between `own` and `other`, so the choice was not blind to it. That difference is not part of the reasoning above. What
protects the test is that the margin was fixed before the new seeds were run.

## Why 2880 seeds

The size uses only the spread of the exploratory differences: standard deviations of 2.98 points (same world) and 6.16
(swapped). To be careful, it takes the upper 95% limits of those estimates, 3.28 and 6.79.

| True difference in both worlds | Chance that both worlds pass |
|---|---|
| 0 | 98% |
| 0.125 points | 91% |
| 0.25 points | 62% |
| 0.5 points in the swapped world, the margin itself | at most 5% |

## Seeds

- None of these seeds appears in another experiment, pilot or test. Used so far: 1-20, 77, 101-140, 201-240, 301-460,
  9000-9303, 9400-9403 and 9500-9659.
- Seed `s + 1000` reuses in its first life the noise that seed `s` has in its second. Each block is therefore shorter
  than 1000 seeds, and blocks are 100,000 apart. They would only overlap after a hundred lives.

## Where it runs

Two nodes, CPU only, through `gato-cluster`. [`plan.csv`](confirmatory/plan.csv) maps every shard to its node: 2304 seeds
on `gato` (i9-13900K) and 576 on `acer` (i5-1335U). Four shards run on both.

- Both nodes run the same 1905 files, Erlang/OTP 28.5 included, checked against a manifest before every shard. Its
  SHA-256 is `044735d0ee8c12ab6bf3a9d1522c54bd9e891257fb75b43c6ac333ea30b94e5e`.
- `libm`, `libc`, `libstdc++` and the kernel version are also identical.
- Before this file was fixed, both nodes ran the exploratory seeds 9500-9531 and gave the same bytes as the original run.

**No GPU.** None of the 307 functions the experiment reaches is native, CUDA, Nx or EXLA, and at run time it loads no GPU
library. The GPU code of this repository trains networks and simulates billiards, so there was nothing equivalent to
benchmark. Writing a GPU version now would change the instrument in the middle of the test.

## Provenance

This file was not committed before the run, because commits were not authorized at that point. The evidence of the order
is in [`confirmatory/ORDER.txt`](confirmatory/ORDER.txt): the hash of this file and the start of each shard.
