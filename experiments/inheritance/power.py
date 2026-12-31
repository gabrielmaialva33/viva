# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy"]
# ///
"""Sample size of the confirmatory run: the chance that both worlds pass. Run with: uv run power.py

Uses the spread of the exploratory differences (percentage points), never their mean.
"""
import numpy as np
from scipy import stats

MARGIN, SEEDS, RUNS = 0.5, 2880, 1_000_000
SPREAD = {"same": 2.98, "swapped": 6.16}  # 160 exploratory seeds
draw = np.random.default_rng(20261231)
careful = {w: s * np.sqrt(159 / stats.chi2.ppf(0.05, 159)) for w, s in SPREAD.items()}


def passes(spread, true):
    mean = true + spread / np.sqrt(SEEDS) * draw.standard_normal(RUNS)
    error = spread * np.sqrt(draw.chisquare(SEEDS - 1, RUNS) / (SEEDS - 1) / SEEDS)
    reach = stats.t.ppf(0.95, SEEDS - 1) * error
    return np.mean((mean - reach > -MARGIN) & (mean + reach < MARGIN))


print("upper 95% limits of the spread:", {w: round(float(s), 2) for w, s in careful.items()})
for true in (0, 0.125, 0.25):
    print(f"true difference {true}: {passes(careful['same'], true) * passes(careful['swapped'], true):.0%}")
print(f"swapped world at the margin: {passes(careful['swapped'], MARGIN):.0%}")
