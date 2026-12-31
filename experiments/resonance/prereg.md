# Resonance: preregistration

Date: 2026-12-31. Not run yet. Exploratory data: [`exploratory/`](exploratory/NOTES.txt).

**Question.** Do souls in similar moods change each other's lives? And if company matters, is it because the others
share her history, or because they answer her?

```text
Fixed 2026-12-31T19:29:13-03:00, before any of the seeds below was run and before the fifth arm existed.

DESIGN
2880 seeds in three blocks: 430000-430959, 530000-530959, 630000-630959. Eight souls per seed, 1800 s at 10 Hz.
Rule under test: Graded(reach 0.25, gain 0.03). Everything else is as in the exploratory run.
Five arms with the same draws in the world and the same noise:
  off       nobody hears anybody
  exact     the rule of the coordinator: at least two of four glyph tokens equal
  graded    she hears the other seven, and they hear her
  shuffled  graded rule, hearing the group of seed + 2000000, which never hears her
  replay    graded rule, hearing a recording of her own seven partners, 60 s late
Replay: the recording is the graded arm of the same seed with nobody struck. At second t she hears second t of it while
t <= 60, and second t - 60 afterwards, tick by tick. She never hears her own recording. The recorded dead are silent.
Each arm has a twin field. There the first soul alive at 600 s takes three threats of 0.8, at 600, 602 and 604 s.
The recording and the strangers are the same in both twins.
The trauma of the exploratory run also runs in every arm. Its recording is the graded group that nobody hurts, from the
first second of the warm-up and with the same delay.

UNITS
Eligibility: the directed pair. Eight souls make 56. A pair is eligible at distance < 0.25 in PAD space.
Response to a wound: the directed pair from the wounded soul to each of the other seven.
Inference: the seed. Pairs of one seed are not independent and never count as separate evidence.

PRIMARY
Metric for Q1-Q4: hostile_share, the share of her living time spent in hostile places. Paired by seed.
  Q1  exact - off         is the exact rule equivalent to no resonance?      Expected: equivalent.
  Q2  graded - off        does graded resonance change it?                   No direction expected.
  Q3  graded - shuffled   does a real partner differ from a stranger?        No direction expected.
  Q4a graded - replay     does it matter that they answer her now?           No direction expected.
  Q4b replay - shuffled   does shared history matter when nobody answers?    No direction expected.
Metric for Q5: moved, how far the wound moved a listener. It is the PAD distance between the listener of the struck twin
and the same listener of the spared twin, averaged over seconds 605-664 while alive in both. Graded arm only.
  Q5  moved(eligible) - moved(far)   does a similar mood carry more?         Expected: positive.
Bands for Q5, read at the end of second 604: the smaller of two distances from the listener of the spared twin, one to
the wounded soul as struck and one to her as spared.
  near < 0.125 <= middle < 0.25 <= outside < 0.5 <= far.    Eligible = near and middle.
A pair counts if both souls are alive in both twins at 604 s and share a living second afterwards.

INTERVALS AND MULTIPLICITY
Six contrasts, Bonferroni: each gets a two-sided interval of 1 - 0.05/6 = 99.17%. All six hold together at 95%.
Q1-Q4: Student t with 2879 degrees of freedom on the paired differences.
Q5: difference of the two pooled means. Standard error by jackknife, leaving out one seed at a time, same t.
Every statement below follows from an interval, so no further correction is needed.

READING, Q1-Q4. Margin: 0.005 (0.5 percentage points) on either side.
  ABSENT      inside (-0.005, +0.005) and contains zero
  SMALL       inside (-0.005, +0.005) and excludes zero
  LARGE       entirely beyond the margin on one side
  PRESENT     excludes zero and crosses a margin
  UNRESOLVED  contains zero and reaches a margin

DECISION. Each question has its own answer. There is no overall verdict.
Q1  ABSENT or SMALL: equivalent. LARGE: not equivalent. Otherwise INCONCLUSIVE.
Q2  LARGE: a change that matters. PRESENT: a change of unresolved size. SMALL: a change below the margin.
    ABSENT: no change that matters. UNRESOLVED: INCONCLUSIVE. The sign is reported.
Q3  Same reading as Q2.
Q4  "Yes" is SMALL, PRESENT or LARGE. "No" is ABSENT.
    a yes, b no: partners matter because they answer.      a no, b yes: shared history is enough.
    both yes: both count, with their signs.                 both no: neither changes behaviour by the margin.
    any UNRESOLVED: INCONCLUSIVE.
Q5  Interval above zero: similar moods carry more. Below zero: they carry less. Contains zero, or fewer than 200 pairs
    in either group: INCONCLUSIVE. There is no margin, so Q5 can never show equivalence.

GATE FOR SIMILARITY
eligible_share: directed pairs at distance < 0.25 at the end of each second, over all directed pairs of living souls.
Its mean over seeds must be between 0.10 and 0.50 in off and in graded.
If not, Q2-Q5 are INCONCLUSIVE about similarity and are reported only as effects of this rule. Q1 does not depend on it.

SECONDARY. A second family of six, with the same 99.17% intervals. It cannot change an answer above.
  others_mood_at_once, struck - spared, graded     expected negative
  others_hostile_change, struck - spared, graded   expected inside (-0.005, +0.005)
  place_contrast, graded - off                     expected negative
  recovery_seconds, graded - off                   expected negative (trauma of four souls: not about similarity)
  harms_per_hour, graded - off                     no direction expected
  harms_per_hour, graded - shuffled                no direction expected
Everything else is descriptive: frequency, intensity, duration, influence, partner_distance, others_elsewhere, survival,
memories, and moved and the dose received from the wounded soul in each of the four bands.

VALIDITY
All 2880 seeds, once each, in the five arms, with every metric named above except the descriptive ones. Otherwise there is no verdict.
In off, shuffled and replay, everything a wound changes in the others is exactly zero. Otherwise there is no verdict.
Repeated shards are identical byte for byte on every node used. Otherwise there is no verdict.

CONDUCT
One run. No result is read before all shards are done. No seed is added or removed and no constant changes after it.
A shard that crashes is run again with the same seeds, and the crash is reported.
```

## Why the reach is 0.25

At reach 1.0 the graded rule fired in 99.4% of the pairs. It hardly told similar moods from different ones, so its
exploratory effects may be those of company in general. That reach was never calibrated.

[`design.py`](design.py) chooses the new one from emotional distances alone. That part reads no outcome.

- **From the data.** Without coupling, two souls are 0.403 apart on average. The runs at reach 0.5, which still made 80%
  of the pairs eligible, give the shape of the distribution. Three families were fitted: gamma, Weibull and lognormal.
  In all three, 0.25 is the largest multiple of 0.05 that leaves at most a third of the pairs eligible: 22% to 30%.
- **From the rule itself.** Two equal souls that nothing disturbs drift apart from noise alone. Half of the time they
  are closer than 0.243. So "similar" means about as close as two undisturbed copies of one soul.

The share is an estimate, because the distribution at 0.25 was never observed. That is why there is a gate.

## Why the gain stays at 0.03

The gain says how hard one partner pulls. At 0.03, seven partners in the same mood pull about as hard as her own
temperament. Keeping it changes one thing at a time.

The price is a weaker dose: with fewer pairs, each less close, the group pulls roughly ten times less than at reach 1.0.
An absence of effect will hold for this dose, not for stronger resonance. A higher gain would draw the souls together
and could saturate the rule again, and no existing data says how much.

## Why the recording is late

These souls have no personality of their own. They start equal and differ in their first place and in their luck. This
leaves few ways to replay a group:

- With the same luck and no delay, she would hear exactly what she hears in `graded`. The arms would be identical.
- With other luck, the recording would be a group of strangers. It would equal `shuffled` by construction.

A delay avoids both. The recorded partners lived with her, heard her and carry traces of what happened to her, but they
cannot answer what she feels now. "Identity" here means this shared history and nothing deeper.

Sixty seconds is six times the 10 s in which a mood returns to its baseline, and about two stays in a place (32 s on
average). It is also short next to the 1800 s of the field, so a slow drift hardly matters.

## Why these margins and bands

Half a point is nine seconds of the 1800. A blow comes every 20 seconds in a hostile place, so that is less than half a
blow, of the 21 that a soul takes. It is the margin of the [inheritance experiment](../inheritance/prereg.md).

The bands split the reach in half and leave a gap before `far`, because a pair just outside may come within reach during
the minute. No order is expected between near and middle: a pull is the closeness times the distance, so it is weak at
both ends. The wound is assigned by the design, but the distance is not. Q5 says where the effect is, not that
similarity causes it.

## Why 2880 seeds

The size uses only the spread of the exploratory differences, never their mean. For `graded - shuffled`, the widest, the
standard deviation is 3.12 points, and its upper 95% limit is 3.44. That was at reach 1.0. At 0.5 it was smaller, 2.39.

| True difference | Chance to exclude zero | Chance to fall inside the margin |
|---|---|---|
| 0 | 0.8% | over 99.9% |
| 0.125 points | 24% | 99.9% |
| 0.25 points | 89% | 89% |
| 0.375 points | 99.9% | 24% |
| 0.5 points, the margin itself | over 99.9% | 0.4% |

With 2880 seeds, a difference of half the margin is found, and also shown to be small, nine times out of ten.

- The calibration added Q5. Six contrasts instead of five widen the intervals by 2%, and the size stays the same.
- The smaller reach made the exploratory effects useless as a guide. So Q2 and Q3 lost their expected direction: hostile
  time rose by 2.3 points at reach 1.0 and fell by 0.6 ± 0.4 at 0.5.
- No spread exists for `replay`. It is assumed to be no larger than that of `graded - shuffled`.
- No pair was ever recorded one by one, so Q5 has no power estimate. It has at most 20,160 pairs.

## What was known

The [exploratory run](exploratory/NOTES.txt) and its sweep had been read, outcomes included, when this was written. This
run does not test what they showed at reach 1.0. Those effects stay exploratory.

## Seeds

No stream of these seeds overlaps one already used, counting the additions of 500,000 (trauma), 2,000,000 (strangers)
and both. Used so far: 1-20, 77, 101-140, 201-240, 301-460, 9000-9303, 9400-9403, 9500-9659, 20000-20007, 20100-20139,
20200-20359, 110000-110959, 210000-210959 and 310000-310959.

## Order of freezing

1. **Criteria.** This file and `design.py`, with their hashes in [`confirmatory/ORDER.txt`](confirmatory/ORDER.txt).
2. **Code.** The `replay` arm, `eligible_share`, `moved` and the pairs by band do not exist yet. They come behind a new
   flag, so the published commands print what they print today. Before the freeze, only these checks are allowed, on seeds
   already used:
   - the four old arms give the same bytes as before, and `exploratory/run.sh` still gives `seeds.csv`;
   - a replay with no delay equals `graded`, and with 60 s it equals `graded` during the first 60 s;
   - in `replay`, a wound changes nothing in the others.

   Nobody computes a contrast with `replay`, or anything at reach 0.25, before step 5.
3. **Analysis.** A script that applies this file, tested on invented numbers.
4. **Freeze.** The commit, the hash of the analysis, the manifest of the files on each node and the map of shards go
   into `ORDER.txt`. This file must be on GitHub, with the hash of step 1, before the first shard.
5. **Run**, once Gabriel authorizes it.

If step 2 or 3 shows that something here cannot be done as written, the change is recorded in `ORDER.txt` with its
reason, before step 4.

Starting point, SHA-256 except for git objects:

```text
commit                              47d88a77edc8001ef157be3e2c0670c03c21a51c
git tree of src/                    8c18511738f11efce6c6206b7ac1d60d169426a8
manifest.toml                       7eb5837126851dad7db0d84e9e9e3ef7ff3ee84d2f2101574525adcd7bc4637f
experiments/resonance/design.py     1399f65e1affb799642ce1af3a45fcf23724a09bf79d6ea00c42bdebe3f666ce
exploratory/seeds.csv               d83f168eeca476fe9c7bb6a69f18c50d9f969c2f12571dae6639e5f1164a5887
exploratory/seeds-gain-0.1.csv      412606deb72eb0b9062ac3f766c7f67f6c85686070e0754df44cc39b0fbe1ada
exploratory/sweep.csv               4ff104cc3a62670487aa9244ff582b6bad9700efd694fe922c30fd215928daa9
```
