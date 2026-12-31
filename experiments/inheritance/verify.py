# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy", "pandas"]
# ///
"""Checks the whole package from the files in this folder only. Run with: uv run verify.py

It shares no code with the experiment: the statistics are recomputed with pandas and SciPy.
"""
import csv, hashlib, pathlib, sys

import numpy as np
import pandas as pd
from scipy import stats

here = pathlib.Path(__file__).parent
run = here / "confirmatory"
WORLDS, ARMS = ("same", "swapped"), ("empty", "own", "other", "shuffled", "places")
METRICS = (
    "early_hostile_share", "early_harms_per_hour", "hostile_share", "late_hostile_share", "harms_per_hour",
    "deaths_per_hour", "mood", "early_deaths", "liberated", "inherited_memories",
)
sha = lambda data: hashlib.sha256(data).hexdigest()


def check(condition, message):
    print("ok  " if condition else "FAIL", message)
    if not condition:
        failures.append(message)


failures = []

# Order: the frozen text is the one whose hash was recorded.
order = (run / "ORDER.txt").read_text()
check(f"prereg.md sha256 {sha((here / 'prereg.md').read_bytes())}" in order, "prereg.md is the text that was frozen")
check(f"plan.csv sha256 {sha((run / 'plan.csv').read_bytes())}" in order, "plan.csv is the plan that was frozen")

# Shards: seeds.csv cut again into shards gives the bytes that each node wrote.
plan = list(csv.DictReader(open(run / "plan.csv")))
shards = list(csv.DictReader(open(run / "shards.csv")))
key = lambda row: (int(row["first_seed"]), int(row["last_seed"]), row["node"], row["role"])
check([key(r) for r in plan] == [key(r) for r in shards], f"the {len(plan)} planned shards ran, each on its node")
manifest = sha((run / "MANIFEST").read_bytes())
check({r["manifest_sha256"] for r in shards} == {manifest}, "every shard ran from the files listed in MANIFEST")
check(manifest in (here / "prereg.md").read_text(), "MANIFEST is the one named in prereg.md")
header, *lines = (run / "seeds.csv").read_text().splitlines(keepends=True)
starts = sorted(int(r["first_seed"]) for r in shards if r["role"] == "main")
seeds_of = {s: [] for s in starts}
owner = {s + i: s for s in starts for i in range(32)}
strangers = 0
for line in lines:
    start = owner.get(int(line.split(",", 1)[0]))
    strangers += start is None
    seeds_of.setdefault(start, []).append(line)
cut = {s: sha((header + "".join(seeds_of[s])).encode()) for s in starts}
check(strangers == 0, "no seed outside the plan")
check(all(cut[int(r["first_seed"])] == r["sha256"] for r in shards), "seeds.csv holds the bytes of every shard")
repeats = [int(r["first_seed"]) for r in shards if r["role"] == "repeat"]
twice = {f: {(r["node"], r["sha256"]) for r in shards if int(r["first_seed"]) == f} for f in repeats}
check(
    all({n for n, _ in v} == {"gato", "acer"} and len({h for _, h in v}) == 1 for v in twice.values()),
    f"shards {repeats} gave the same bytes on both nodes",
)

# Completeness.
data = pd.read_csv(run / "seeds.csv")
planned = {s + i for s in starts for i in range(32)}
check(set(data.seed) == planned and len(planned) == 2880, f"{data.seed.nunique()} seeds, the planned ones")
check(not data.duplicated(["seed", "world", "arm", "metric"]).any(), "no seed, world, arm and metric repeated")
wanted = {(w, a, m) for w in WORLDS for a in ARMS for m in METRICS + ("moved_memories",) * (a == "shuffled")}
found = data.groupby(["world", "arm", "metric"]).seed.nunique()
check(set(found.index) == wanted and (found == 2880).all(), f"all {len(wanted)} world, arm and metric cells full")
check(bool(np.isfinite(data.value).all()), f"{len(data)} finite values")

# Statistics.
wide = data.pivot(index=["world", "metric", "seed"], columns="arm", values="value")
rows = [r for r in csv.reader(open(run / "summary.csv")) if r[0] != "world"]
near = lambda text, value: abs(float(text) - value) <= 5.1e-6
wrong = 0
for world, arm, metric, mean, error in (r for r in rows if len(r) == 5):
    cell = wide.loc[(world, metric)]
    first, _, second = arm.partition("-")
    values = cell[first] - cell[second] if second else cell[first]
    wrong += not (near(mean, values.mean()) and near(error, values.sem()))
summary = sum(len(r) == 5 for r in rows)
check(summary == 262 and wrong == 0, f"{summary} lines of summary.csv recomputed, {wrong} different")

passed = []
for world, pair, metric, margin, n, mean, error, low, high, p, verdict in (r for r in rows if len(r) == 11):
    cell = wide.loc[(world, metric)]
    d, m = cell.other - cell.own, float(margin)
    lo, hi = stats.t.interval(0.90, len(d) - 1, d.mean(), d.sem())
    worst = max(stats.ttest_1samp(d, -m, alternative="greater").pvalue, stats.ttest_1samp(d, m, alternative="less").pvalue)
    same = np.allclose([float(low), float(high), float(p)], [lo, hi, worst], rtol=1e-6, atol=1e-12)
    passed.append(-m < lo and hi < m and m == 0.005 and int(n) == 2880)
    check(same and (verdict == "equivalent") == passed[-1], f"{world}: 90% interval {lo:+.5f} to {hi:+.5f}, {verdict}")
check(len(passed) == 2, "both worlds were tested")

# Exploratory data.
notes = (here / "exploratory/NOTES.txt").read_text()
for name in ("seeds.csv", "summary.csv"):
    check(f"{sha((here / 'exploratory' / name).read_bytes())}  {name}" in notes, f"exploratory/{name} has the recorded hash")

print("\nVerdict by the frozen rule:", "EQUIVALENT" if len(passed) == 2 and all(passed) else "INCONCLUSIVE")
sys.exit(f"{len(failures)} checks failed" if failures else 0)
