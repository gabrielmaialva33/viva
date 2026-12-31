# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy"]
# ///
"""Applies prereg.md to the confirmatory run. Run with: uv run analyse.py <seeds.csv> <shards.csv>

seeds.csv holds the rows of `resonance --replay --per-seed`: seed,arm,metric,value. shards.csv has one line per shard
that ran, with at least first_seed, last_seed, node, role (main or repeat) and the sha256 of its output, header
included. If the run is not valid, this prints why and no estimate at all.

prereg.md leaves three readings open. The program that measures them (src/viva/experiments/coupling.gleam) and this
script use the same ones:

1. Dose: intensity times seconds that a listener received from the wounded soul during seconds 605-664 of the struck
   twin. It is descriptive only, and no answer depends on it.
2. eligible_share: always the pairs inside the group under study, also in the arms where she hears strangers or a
   recording. It says how similar her group is, not how similar the souls she hears are.
3. A valid pair: both souls are alive in both twins at the end of second 604, and there is at least one second in
   605-664 when both are alive in both twins.
"""
import csv
import hashlib
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats

SEEDS = tuple(first + i for first in (430_000, 530_000, 630_000) for i in range(960))
ARMS = ("off", "exact", "graded", "shuffled", "replay")
MARGIN = 0.005
FAMILY = 6
LEVEL = 1 - 0.05 / FAMILY
GATE = (0.10, 0.50)
FEWEST_PAIRS = 200
BANDS = ("near", "middle", "outside", "far")
ELIGIBLE = ("near", "middle")

# Named in prereg.md outside the descriptive list: every seed must have them in every arm.
REQUIRED = (
    "hostile_share", "eligible_share", "others_mood_at_once", "others_hostile_change", "place_contrast",
    "recovery_seconds", "harms_per_hour", *(f"moved_{what}_{band}" for band in BANDS for what in ("pairs", "sum")),
)
# What a wound changes in the others, in the field and in the trauma. Zero where nobody can hear her.
CAUSED = (
    "others_mood_at_once", "others_mood_change", "others_elsewhere", "others_hostile_change", "others_harms_change",
    "others_deaths_change", "others_memory_change", "contagion", "contagion_peak", "contagion_seconds",
    *(f"moved_sum_{band}" for band in BANDS),
)
DEAF = ("off", "shuffled", "replay")
DESCRIPTIVE = (
    "resonance_rate", "resonance_intensity", "resonance_seconds", "influence", "partner_distance", "others_elsewhere",
    "survival", "memories", "eligible_share",
)
# Metric, arm, reference (None: the metric is already struck minus spared) and what prereg.md expects.
SECONDARY = (
    ("others_mood_at_once", "graded", None, "negative"),
    ("others_hostile_change", "graded", None, "inside"),
    ("place_contrast", "graded", "off", "negative"),
    ("recovery_seconds", "graded", "off", "negative"),
    ("harms_per_hour", "graded", "off", None),
    ("harms_per_hour", "graded", "shuffled", None),
)


# VALIDITY


def read(lines, seeds=SEEDS):
    """The values as table[arm][metric], one per seed in the order of `seeds` (NaN if absent), and what is wrong."""
    place = {seed: i for i, seed in enumerate(seeds)}
    table = {arm: defaultdict(lambda: np.full(len(seeds), np.nan)) for arm in ARMS}
    problems = Counter()
    seen = set()
    rows = csv.reader(lines)
    if next(rows, None) != ["seed", "arm", "metric", "value"]:
        return table, ["the header is not seed,arm,metric,value"]
    for row in rows:
        try:
            seed, arm, metric, value = int(row[0]), row[1], row[2], float(row[3])
            assert len(row) == 4
        except (ValueError, IndexError, AssertionError):
            problems["lines that cannot be read"] += 1
            continue
        if seed not in place or arm not in table:
            problems["rows of a seed or arm that was not planned"] += 1
        elif (seed, arm, metric) in seen:
            problems["values given twice"] += 1
        elif not math.isfinite(value):
            problems["values that are not finite"] += 1
        else:
            table[arm][metric][place[seed]] = value
        seen.add((seed, arm, metric))
    table = {arm: dict(metrics) for arm, metrics in table.items()}
    nothing = np.full(len(seeds), np.nan)
    for arm in ARMS:
        needed = REQUIRED + (CAUSED if arm in DEAF else ())
        for metric in dict.fromkeys(needed):
            absent = int(np.isnan(table[arm].get(metric, nothing)).sum())
            if absent:
                problems[f"seeds without {metric} in {arm}"] = absent
        if arm in DEAF:
            for metric in CAUSED:
                changed = int(np.count_nonzero(np.nan_to_num(table[arm].get(metric, nothing))))
                if changed:
                    problems[f"seeds where a wound changed {metric} in {arm}"] = changed
        pairs = np.array([table[arm].get(f"moved_pairs_{band}", nothing) for band in BANDS])
        wrong = (pairs < 0).any(0) | (pairs % 1 > 0).any(0) | (pairs.sum(0) > 7)
        if wrong.any():
            problems[f"seeds with an impossible number of pairs in {arm}"] = int(wrong.sum())
    return table, [f"{count} {what}" for what, count in problems.items()]


def check_shards(text, shards, seeds=SEEDS):
    """What is wrong between the joined rows and the shards that each node wrote."""
    header, *lines = text.splitlines(keepends=True)
    by_seed = defaultdict(list)
    for line in lines:
        by_seed[line.split(",", 1)[0]].append(line)
    problems, covered, runs = [], [], defaultdict(list)
    for shard in shards:
        first, last = int(shard["first_seed"]), int(shard["last_seed"])
        runs[first, last].append(shard)
        if shard["role"] == "main":
            covered += range(first, last + 1)
        rows = "".join(line for seed in range(first, last + 1) for line in by_seed[str(seed)])
        if hashlib.sha256((header + rows).encode()).hexdigest() != shard["sha256"]:
            problems.append(f"shard {first} of {shard['node']} is not what the joined file holds")
    if sorted(covered) != sorted(seeds):
        problems.append("the main shards do not cover every seed once")
    repeated = {span: found for span, found in runs.items() if len(found) > 1}
    for (first, _), found in repeated.items():
        if len({shard["sha256"] for shard in found}) > 1:
            problems.append(f"repeated shard {first} is not identical")
    compared = {shard["node"] for found in repeated.values() for shard in found}
    for node in sorted({shard["node"] for shard in shards} - compared):
        problems.append(f"no repeated shard ran on {node}")
    return problems


# INTERVALS


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float

    @property
    def has_zero(self):
        return self.low <= 0 <= self.high


def around(estimate, error, seeds):
    reach = stats.t.ppf(1 - 0.05 / FAMILY / 2, seeds - 1) * error
    return Interval(float(estimate), float(estimate - reach), float(estimate + reach))


def of_mean(values):
    """Q1-Q4 and the secondary family: one paired difference per seed."""
    return around(values.mean(), values.std(ddof=1) / math.sqrt(len(values)), len(values))


def pooled(table, bands, what, arm="graded"):
    """Sum of `what` and number of pairs of each seed, over some bands."""
    return (
        np.sum([table[arm][f"{what}_sum_{band}"] for band in bands], axis=0),
        np.sum([table[arm][f"moved_pairs_{band}"] for band in bands], axis=0),
    )


def of_pooled_means(first, second):
    """Q5: difference of two means over all pairs. The error leaves out one seed, with all its pairs, at a time."""
    without = [(total.sum() - total) / (pairs.sum() - pairs) for total, pairs in (first, second)]
    left = without[0] - without[1]
    n = len(left)
    error = math.sqrt((n - 1) / n * np.sum((left - left.mean()) ** 2))
    whole = [total.sum() / pairs.sum() for total, pairs in (first, second)]
    return around(whole[0] - whole[1], error, n)


# READING AND DECISION


def reading(interval):
    if -MARGIN < interval.low and interval.high < MARGIN:
        return "ABSENT" if interval.has_zero else "SMALL"
    if interval.low > MARGIN or interval.high < -MARGIN:
        return "LARGE"
    return "UNRESOLVED" if interval.has_zero else "PRESENT"


def sign(interval):
    return "higher" if interval.estimate > 0 else "lower"


def answer_equivalence(read):
    return {"ABSENT": "EQUIVALENT", "SMALL": "EQUIVALENT", "LARGE": "NOT EQUIVALENT"}.get(read, "INCONCLUSIVE")


def answer_change(interval):
    read = reading(interval)
    return {
        "LARGE": f"A CHANGE THAT MATTERS, {sign(interval)}",
        "PRESENT": f"A CHANGE OF UNRESOLVED SIZE, {sign(interval)}",
        "SMALL": f"A CHANGE BELOW THE MARGIN, {sign(interval)}",
        "ABSENT": "NO CHANGE THAT MATTERS",
        "UNRESOLVED": "INCONCLUSIVE",
    }[read]


def answer_partner(answering, history):
    """Q4 from graded - replay and replay - shuffled."""
    if "UNRESOLVED" in (reading(answering), reading(history)):
        return "INCONCLUSIVE"
    match reading(answering) != "ABSENT", reading(history) != "ABSENT":
        case True, False:
            return f"PARTNERS MATTER BECAUSE THEY ANSWER, {sign(answering)}"
        case False, True:
            return f"SHARED HISTORY IS ENOUGH, {sign(history)}"
        case True, True:
            return f"BOTH COUNT: answering {sign(answering)}, history {sign(history)}"
        case _:
            return "NEITHER CHANGES BEHAVIOUR BY THE MARGIN"


def answer_similarity(interval, eligible, far):
    if min(eligible, far) < FEWEST_PAIRS or interval.has_zero:
        return "INCONCLUSIVE"
    return "SIMILAR MOODS CARRY MORE" if interval.low > 0 else "SIMILAR MOODS CARRY LESS"


def answer_expected(interval, expected):
    if expected == "inside":
        return {"ABSENT": "as expected", "SMALL": "as expected", "LARGE": "not as expected"}.get(
            reading(interval), "inconclusive"
        )
    if interval.has_zero:
        return "inconclusive"
    if expected is None:
        return sign(interval)
    return "as expected" if interval.high < 0 else "not as expected"


def analyse(table):
    """Every answer of prereg.md, for a table that passed `read`."""
    paired = lambda one, other, metric="hostile_share": of_mean(table[one][metric] - table[other][metric])
    contrasts = {
        "Q1  exact - off": paired("exact", "off"),
        "Q2  graded - off": paired("graded", "off"),
        "Q3  graded - shuffled": paired("graded", "shuffled"),
        "Q4a graded - replay": paired("graded", "replay"),
        "Q4b replay - shuffled": paired("replay", "shuffled"),
    }
    q1, q2, q3, q4a, q4b = contrasts.values()
    similar, far = pooled(table, ELIGIBLE, "moved"), pooled(table, ("far",), "moved")
    counts = int(similar[1].sum()), int(far[1].sum())
    # Below the minimum there is no answer, and a mean of no pairs would not exist.
    q5 = of_pooled_means(similar, far) if min(counts) >= FEWEST_PAIRS else None
    shares = {arm: float(table[arm]["eligible_share"].mean()) for arm in ("off", "graded")}
    answers = {
        "Q1": answer_equivalence(reading(q1)),
        "Q2": answer_change(q2),
        "Q3": answer_change(q3),
        "Q4": answer_partner(q4a, q4b),
        "Q5": answer_similarity(q5, *counts) if q5 else "INCONCLUSIVE",
    }
    secondary = [
        (metric, arm, other, expected, paired(arm, other, metric) if other else of_mean(table[arm][metric]))
        for metric, arm, other, expected in SECONDARY
    ]
    return {
        "contrasts": contrasts,
        "moved": q5,
        "pairs": counts,
        "eligible_share": shares,
        "gate": all(GATE[0] <= share <= GATE[1] for share in shares.values()),
        "answers": answers,
        "secondary": secondary,
    }


def report(table):
    found = analyse(table)
    show = lambda i: f"{i.estimate:+.6f}  [{i.low:+.6f}, {i.high:+.6f}]"
    yield f"VALID. Intervals of {LEVEL:.2%}, six in each family."
    yield "\nGATE FOR SIMILARITY"
    for arm, share in found["eligible_share"].items():
        yield f"  eligible_share, {arm}: {share:.4f}"
    yield f"  {'PASSED' if found['gate'] else 'FAILED'}: both must be between {GATE[0]:.2f} and {GATE[1]:.2f}"
    yield f"\nPRIMARY. hostile_share, margin {MARGIN}"
    for name, interval in found["contrasts"].items():
        yield f"  {name:22} {show(interval)}  {reading(interval)}"
    yield f"Q5: moved, graded, {found['pairs'][0]} eligible pairs and {found['pairs'][1]} far pairs"
    moved = show(found["moved"]) if found["moved"] else f"fewer than {FEWEST_PAIRS} pairs in a group"
    yield f"  Q5  eligible - far     {moved}"
    yield "\nANSWERS. Higher or lower is the first arm of a contrast against the second"
    for question, answer in found["answers"].items():
        if question != "Q1" and not found["gate"]:
            answer = f"INCONCLUSIVE about similarity. As an effect of this rule only: {answer}"
        yield f"  {question}  {answer}"
    yield "\nSECONDARY. It changes no answer above"
    for metric, arm, reference, expected, interval in found["secondary"]:
        name = f"{metric}, {arm}" + (f" - {reference}" if reference else ", struck - spared")
        wanted = {None: "no direction", "inside": "inside the margin"}.get(expected, expected)
        yield f"  {name:48} {show(interval)}  expected {wanted}: {answer_expected(interval, expected)}"
    yield "\nDESCRIPTIVE. Mean and standard error over the seeds that have the metric"
    for metric in DESCRIPTIVE:
        cells = []
        for arm in ARMS:
            values = table[arm].get(metric, np.array([]))
            values = values[~np.isnan(values)]
            error = values.std(ddof=1) / math.sqrt(len(values)) if len(values) > 1 else math.nan
            cells.append(f"{arm} {values.mean():.5g} ± {error:.2g} (n {len(values)})" if len(values) else f"{arm} -")
        yield f"  {metric}: " + ", ".join(cells)
    yield "By distance to the wounded soul, graded: pairs, mean moved, mean dose (intensity x seconds, struck twin)"
    for band in BANDS:
        means = []
        for what in ("moved", "dose"):
            if f"{what}_sum_{band}" not in table["graded"]:
                means.append("-")
                continue
            total, pairs = pooled(table, (band,), what)
            means.append(f"{np.nansum(total) / pairs.sum():.5g}" if pairs.sum() else "-")
        yield f"  {band}: {int(table['graded'][f'moved_pairs_{band}'].sum())}, " + ", ".join(means)


def frozen(here):
    """prereg.md must be the text whose hash was recorded before the run."""
    found = hashlib.sha256((here / "prereg.md").read_bytes()).hexdigest()
    return f"prereg.md sha256 {found}\n" in (here / "confirmatory/ORDER.txt").read_text()


def main(rows, shards, here=Path(__file__).parent, seeds=SEEDS):
    text = Path(rows).read_text()
    table, problems = read(text.splitlines(), seeds)
    with open(shards, newline="") as file:
        problems += check_shards(text, list(csv.DictReader(file)), seeds) if text else []
    if not frozen(here):
        problems.append("prereg.md is not the text in ORDER.txt")
    if problems:
        print("NOT VALID, so there is no verdict and no estimate is shown:")
        print("\n".join(f"  {problem}" for problem in problems))
        return 1
    print("\n".join(report(table)))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: analyse.py <seeds.csv> <shards.csv>")
    sys.exit(main(*sys.argv[1:]))
