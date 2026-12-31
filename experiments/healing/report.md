# Healing: does she learn that a place became safe?

Date: 2026-12-31 · Code: `eda7a18` · Command: [`run.sh`](run.sh) · Criteria: [`prereg.md`](prereg.md)

Memory made souls avoid places that hurt them, and made trauma last eleven times longer
([module ablation](../module-ablation/report.md)). It also kept them away from places that had stopped hurting.
Raw output: [`healing.csv`](healing.csv).

```bash
gleam run -- healing --seeds=40 --first-seed=201   # about a minute on 20 cores
```

<!-- live: healing -->

## Mechanism

Nothing is erased. `viva/memory/safety` keeps, per place, the time lived there and the blows taken there.
From these it derives the blows that should have come since the last one and did not:

    missed = blows / (exposure at last blow + 60 s) * calm exposure since then
    trust  = 1 / (1 + 1000 * exp(-missed))

`trust` removes the weight of the *painful* memories of that place from the recollection. Other memories of
the place keep their weight, and so do the painful ones in the bank.

- Only time lived in the place counts. Staying away teaches nothing.
- One new blow brings the fear back at once, even one too weak to be remembered.
- Healing never lowers the mood below what remembering would give.
- Fear inherited from another life can heal too, and healing is inherited with it ([rebirth](../rebirth/report.md)).
- She is never told whether a place is hostile.
- `VivaConfig.healing: False` gives the previous behaviour, byte for byte in the `modules` output.

Calm is measured against the rate of each place because a fixed wait is only right for one rate. 60 to 135
calm seconds are strong evidence where blows come every 20 s, and almost none where they come every 100 s.

## Experiment

Same field and trauma protocols as the module ablation, 40 unused seeds, 8 souls, one simulated hour. Hostile
places hurt with probability 0.05 or 0.01 per second; in the "ends" worlds they stop halfway. The criteria were
written down before the first run and no constant was changed after it.

| Criterion | Result (seeds 201-240) | |
|---|---|---|
| Danger ends (0.05): more time in the former hostile places, t > 4 | +4.0 ± 0.6 points, t = 6.3 | pass |
| Danger stays: added hostile time below 1.5 points (95% bound) | 0.0 ± 0.1 (0.05) and 0.0 ± 0.1 (0.01) | pass |
| Danger stays: survival not lower, t > -2.5 | t = 1.2 and 0.2 | pass |
| Recovery from trauma at least halves | 670 s to 445 s, -34% | **fail** |
| Returning to the place hurts less, t < -4 | 0.116 to 0.000 | pass |

Time in the former hostile places after the danger ended (0.05):

| Before | With healing | Place-blind |
|---|---|---|
| 37.8% | 41.8% | 49.6% |

This is the second run. The first (seeds 101-140) gave the same verdicts with a smaller first effect, +2.6 ± 0.6
points, t = 4.1. A code review then found bugs in the healing code and in two metrics, so the run was repeated
on new seeds after the fixes.

## Reading

- She heals where she stays, and it costs no measurable safety where the danger is real.
- Healing closes about a third of the gap (a quarter in the first run) to a soul that does not know places. The rest is likely avoidance
  itself: a soul that leaves early gathers little calm, as in avoidance that protects fear from extinction in
  people (Lovibond et al. 2009). This was not tested.
- With rare blows (0.01) half an hour is too short to learn that they stopped, and nothing changes.
- Calm is not proof. Where blows are independent, no finite wait separates "became safe" from "lucky"; the odds
  constant only sets how often she is wrong.
- One world and one parameter set, as in the module ablation. This says nothing about consciousness.

## References

- Bouton & King (1983), renewal and reinstatement of extinguished fear.
- Quirk (2002), extinction memory coexists with the fear memory.
- Lovibond et al. (2009), avoidance protects fear from extinction.
