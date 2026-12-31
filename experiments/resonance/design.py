# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy"]
# ///
"""Reach and sample size of the confirmatory run. Run with: uv run design.py

The reach comes from emotional distances only: this part never reads an outcome.
The sample size uses the spread of the exploratory differences, never their mean.
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import integrate, optimize, stats

HERE = Path(__file__).parent / "exploratory"


def read(name, metrics):
    values = defaultdict(dict)
    with open(HERE / name, newline="") as file:
        for row in csv.DictReader(file):
            if row["metric"] in metrics:
                key = (row.get("gain", ""), row.get("reach", ""), row["arm"], row["metric"])
                values[key][int(row["seed"])] = float(row["value"])
    return values


# REACH. Only the mean distance is known without coupling. The shape comes from the runs that also
# counted the pairs below 0.5 and below 1.0, and is then scaled to the mean without coupling.
DISTANCES = {"partner_distance", "resonance_rate"}
sweep, main = read("sweep.csv", DISTANCES), read("seeds.csv", DISTANCES)
mean = lambda key, source=sweep: float(np.mean(list(source[key].values())))
half = [("0.03", "0.5", arm) for arm in ("graded", "shuffled")]
weak = [("0.01", "1.0", arm) for arm in ("graded", "shuffled")]
apart = np.mean([mean((*k, "partner_distance")) for k in half])
below_half = np.mean([mean((*k, "resonance_rate")) for k in half])
free = mean(("", "", "off", "partner_distance"), main)
print(f"mean distance: {free:.3f} without coupling, {apart:.3f} at reach 0.5; pairs below 0.5 there: {below_half:.3f}")

SHAPES = {
    "gamma": lambda s, m: stats.gamma(s, scale=m / s),
    "weibull": lambda s, m: stats.weibull_min(s, scale=m / stats.weibull_min(s).mean()),
    "lognormal": lambda s, m: stats.lognorm(1 / s, scale=m / np.exp(1 / s**2 / 2)),
}
REACHES = np.arange(1, 21) / 20
eligible = {}
for name, shape in SHAPES.items():
    # The smallest shape parameter that reproduces the share below 0.5.
    grid = np.linspace(1.05, 8, 2000)
    gap = np.array([shape(s, apart).cdf(0.5) - below_half for s in grid])
    crossing = np.flatnonzero(np.diff(np.sign(gap)))
    if len(crossing):
        low, high = grid[crossing[0]], grid[crossing[0] + 1]
        s = optimize.brentq(lambda s: shape(s, apart).cdf(0.5) - below_half, low, high)
    else:
        s = grid[np.argmin(abs(gap))]
    near_one = shape(s, np.mean([mean((*k, "partner_distance")) for k in weak])).cdf(1.0)
    seen = np.mean([mean((*k, "resonance_rate")) for k in weak])
    alone = shape(s, free)
    eligible[name] = alone.cdf(REACHES)
    closeness = integrate.quad(lambda d: (1 - d / 0.25) * alone.pdf(d), 0, 0.25)[0]
    shares = " ".join(f"{alone.cdf(r):.2f}" for r in (0.125, 0.25, 0.5, 1.0))
    print(f"{name}: shape {s:.2f}, misfit {shape(s, apart).cdf(0.5) - below_half:+.3f}")
    print(f"  check at gain 0.01: {near_one:.3f} of the pairs below 1.0, seen {seen:.3f}")
    print(f"  without coupling, below 0.125/0.25/0.5/1.0: {shares}; mean closeness at 0.25: {closeness:.3f}")
worst = np.max(list(eligible.values()), axis=0)
# The same length from the rule itself: two equal souls that nothing disturbs, noise 0.05, return rate 0.1.
rest = stats.maxwell(scale=(2 * 0.05**2 / (2 * 0.1)) ** 0.5)
print(f"two undisturbed souls: median distance {rest.median():.3f}, below 0.25 {rest.cdf(0.25):.2f} of the time")
chosen = REACHES[worst <= 1 / 3].max()
print(f"largest multiple of 0.05 with at most a third of the pairs eligible, in every shape: {chosen:.2f}")

# SAMPLE SIZE. Percentage points of hostile_share.
MARGIN, SEEDS, CONTRASTS, RUNS = 0.5, 2880, 6, 1_000_000
outcome = read("seeds.csv", {"hostile_share"})
hostile = {arm: outcome["", "", arm, "hostile_share"] for arm in ("off", "exact", "graded", "shuffled")}
draw = np.random.default_rng(20261231)
for one, other in (("exact", "off"), ("graded", "off"), ("graded", "shuffled")):
    differences = [100 * (hostile[one][s] - hostile[other][s]) for s in sorted(hostile[other])]
    n = len(differences)
    spread = np.std(differences, ddof=1)
    careful = spread * np.sqrt((n - 1) / stats.chi2.ppf(0.05, n - 1))
    reach = stats.t.ppf(1 - 0.05 / CONTRASTS / 2, SEEDS - 1)
    width = reach * careful / SEEDS**0.5
    print(f"{one}-{other}: spread {spread:.2f}, upper 95% limit {careful:.2f}, half width {width:.3f}")
    for true in (0, 0.125, 0.25, 0.375, 0.5):
        centre = true + careful / SEEDS**0.5 * draw.standard_normal(RUNS)
        wide = reach * careful * np.sqrt(draw.chisquare(SEEDS - 1, RUNS) / (SEEDS - 1) / SEEDS)
        inside = np.mean((centre - wide > -MARGIN) & (centre + wide < MARGIN))
        print(f"  true {true}: excludes zero {np.mean(abs(centre) > wide):.1%}, inside the margin {inside:.1%}")
