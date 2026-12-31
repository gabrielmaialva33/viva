# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy"]
# ///
"""Tests of analyse.py on invented numbers. Run with: uv run test_analyse.py

Nothing here comes from a simulation of souls. The seeds are numbered from 1, so no table can be taken for the real one.
"""
import contextlib
import csv
import hashlib
import io
import itertools
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import stats

import analyse as a

HERE = Path(__file__).parent
PREREG = (HERE / "prereg.md").read_text()
N = 2880
FAKE = tuple(range(1, N + 1))


def invent(rng, seeds=N, shift=None, spread=0.02, share=0.3, near=0.02, far=0.01):
    """A table with planted effects. `shift` moves hostile_share of an arm."""
    shift = shift or {}
    luck = rng.normal(0.25, 0.02, seeds)
    table = {}
    for arm in a.ARMS:
        deaf = arm in a.DEAF
        caused = lambda mean, sd: np.zeros(seeds) if deaf else rng.normal(mean, sd, seeds)
        metrics = {name: caused(0.0, 0.01) for name in a.CAUSED}
        metrics |= {
            "hostile_share": luck + shift.get(arm, 0) + rng.normal(0, spread, seeds),
            "eligible_share": rng.normal(share, 0.02, seeds),
            "place_contrast": rng.normal(0.4 - 0.05 * (arm == "graded"), 0.03, seeds),
            "recovery_seconds": rng.normal(400 - 40 * (arm == "graded"), 30, seeds),
            "harms_per_hour": rng.normal(42, 5, seeds),
            "others_mood_at_once": caused(-0.01, 0.01),
        }
        bands = rng.multinomial(7, [0.05, 0.25, 0.4, 0.3], seeds).astype(float)
        for i, band in enumerate(a.BANDS):
            metrics[f"moved_pairs_{band}"] = bands[:, i]
            moved = near if band in a.ELIGIBLE else far
            metrics[f"moved_sum_{band}"] = np.zeros(seeds) if deaf else bands[:, i] * rng.gamma(2, moved / 2, seeds)
            metrics[f"dose_sum_{band}"] = np.zeros(seeds) if deaf else bands[:, i] * 0.5
        table[arm] = metrics
    return table


def lines_of(table):
    seeds = len(table["off"]["hostile_share"])
    return ["seed,arm,metric,value"] + [
        f"{seed + 1},{arm},{metric},{float(values[seed])!r}"
        for seed in range(seeds)
        for arm, metrics in table.items()
        for metric, values in metrics.items()
    ]


def interval(low, high):
    return a.Interval((low + high) / 2, low, high)


EXAMPLE = {
    "ABSENT": interval(-0.001, 0.002), "SMALL": interval(0.001, 0.004), "LARGE": interval(-0.03, -0.01),
    "PRESENT": interval(0.001, 0.02), "UNRESOLVED": interval(-0.001, 0.02),
}


class Frozen(unittest.TestCase):
    """The constants are those of prereg.md."""

    def test_seeds(self):
        blocks = re.search(r"2880 seeds in three blocks: ([\d, -]+)\.", PREREG)[1]
        planned = [s for block in blocks.split(", ") for s in range(int(block[:6]), int(block[7:]) + 1)]
        self.assertTrue(planned == list(a.SEEDS))  # assertEqual takes minutes to show a difference this long
        self.assertEqual(len(a.SEEDS), 2880)

    def test_numbers(self):
        self.assertIn("Margin: 0.005 (0.5 percentage points)", PREREG)
        self.assertIn("1 - 0.05/6 = 99.17%", PREREG)
        self.assertIn("between 0.10 and 0.50 in off and in graded", PREREG)
        self.assertIn("fewer than 200 pairs", PREREG)
        self.assertEqual((a.MARGIN, a.FAMILY, a.GATE, a.FEWEST_PAIRS), (0.005, 6, (0.10, 0.50), 200))
        self.assertAlmostEqual(a.LEVEL, 0.991667, 6)

    def test_contrasts_and_secondary_family(self):
        primary = PREREG[PREREG.index("PRIMARY") : PREREG.index("Metric for Q5")]
        named = re.findall(r"^  (Q\w+) +(\w+) - (\w+)", primary, re.M)
        found = a.analyse(invent(np.random.default_rng(0)))
        names = [re.sub(" +", " ", name) for name in found["contrasts"]]
        self.assertEqual(names, [f"{q} {x} - {y}" for q, x, y in named])
        text = PREREG[PREREG.index("SECONDARY. A second") : PREREG.index("Everything else is descriptive")]
        rows = []
        for metric, what, expected in re.findall(r"^  (\w+), (.+?)   *(expected \w+|no direction)", text, re.M):
            arm, reference = ("graded", None) if what.startswith("struck") else what.split(" - ")
            expected = None if expected == "no direction" else expected.removeprefix("expected ")
            rows.append((metric, arm, reference, expected))
        self.assertEqual(rows, list(a.SECONDARY))
        self.assertEqual(len(rows), a.FAMILY)

    def test_the_program_prints_these_names(self):
        """Read in the source only: no output of the program is used here."""
        code = HERE / "../../src/viva/experiments"
        source = (code / "coupling.gleam").read_text() + (code / "module_ablation.gleam").read_text()
        names = set(a.REQUIRED + a.CAUSED + a.DESCRIPTIVE)
        for metric in names:
            stem, band = re.fullmatch(r"(moved_pairs_|moved_sum_)?(\w+)", metric).groups()
            for text in filter(None, (stem, band)):
                self.assertIn(f'"{text}"', source, metric)
        self.assertIn('"dose_sum_"', source)
        self.assertIn('["seed,arm,metric,value", ..rows]', source)
        for arm in a.ARMS:
            self.assertIn(f'-> "{arm}"', source)
        # Erlang writes small numbers like this.
        table, _ = a.read(["seed,arm,metric,value", "1,off,mood,-1.25e-4"], (1,))
        self.assertEqual(table["off"]["mood"][0], -0.000125)

    def test_text_is_the_frozen_one(self):
        self.assertTrue(a.frozen(HERE))

    def test_the_three_readings_are_written_down(self):
        for reading in ("1. Dose:", "2. eligible_share:", "3. A valid pair:"):
            self.assertIn(reading, a.__doc__)


class Intervals(unittest.TestCase):
    def test_paired_interval_is_that_of_scipy(self):
        rng = np.random.default_rng(1)
        x, y = rng.normal(0.2, 0.03, N), rng.normal(0.21, 0.03, N)
        mine = a.of_mean(x - y)
        theirs = stats.ttest_rel(x, y).confidence_interval(1 - 0.05 / 6)
        np.testing.assert_allclose([mine.low, mine.high], [theirs.low, theirs.high], rtol=1e-12)

    def test_jackknife_is_the_slow_one(self):
        rng = np.random.default_rng(2)
        pairs = [rng.integers(0, 5, 60).astype(float) for _ in range(2)]
        totals = [p * rng.gamma(2, 0.01, 60) for p in pairs]
        mean = lambda i, keep: totals[i][keep].sum() / pairs[i][keep].sum()
        left = np.array([mean(0, k) - mean(1, k) for k in (np.arange(60) != i for i in range(60))])
        error = np.sqrt(59 / 60 * ((left - left.mean()) ** 2).sum())
        reach = stats.t.ppf(1 - 0.05 / 12, 59) * error
        everyone = np.ones(60, bool)
        mine = a.of_pooled_means(*zip(totals, pairs))
        self.assertAlmostEqual(mine.estimate, mean(0, everyone) - mean(1, everyone), 14)
        self.assertAlmostEqual(mine.high - mine.estimate, reach, 14)

    def test_pairs_weigh_the_same_and_not_the_seeds(self):
        table = invent(np.random.default_rng(3))
        graded = table["graded"]
        for band in a.BANDS:
            graded[f"moved_pairs_{band}"] = np.zeros(N)
            graded[f"moved_sum_{band}"] = np.zeros(N)
        graded["moved_pairs_near"][:300], graded["moved_sum_near"][:300] = 1, 0.6
        graded["moved_pairs_middle"][300:400], graded["moved_sum_middle"][300:400] = 3, 0.6  # 0.2 each
        graded["moved_pairs_far"][:300], graded["moved_sum_far"][:300] = 1, 0.1
        found = a.analyse(table)
        self.assertEqual(found["pairs"], (600, 300))
        self.assertAlmostEqual(found["moved"].estimate, 0.4 - 0.1, 12)

    def test_the_six_intervals_hold_together(self):
        """Coverage with correlated arms, skewed values and several pairs per seed, against the promised 95%."""
        rng, runs = np.random.default_rng(4), 6000
        alone, together = 0, 0
        for _ in range(runs):
            table = invent(rng, 400, shift={"graded": 0.01, "replay": 0.004})
            found = a.analyse(table)
            true = (0, 0.01, 0.01, 0.006, 0.004)
            holds = [i.low <= t <= i.high for i, t in zip(found["contrasts"].values(), true)]
            holds.append(found["moved"].low <= 0.01 <= found["moved"].high)
            alone += sum(holds)
            together += all(holds)
        print(f"\n  coverage of one interval {alone / runs / 6:.2%}, promised 99.17%")
        print(f"  coverage of all six {together / runs:.2%}, at least 95% promised")
        self.assertGreater(together / runs, 0.95 - 3 * (0.05 * 0.95 / runs) ** 0.5)
        self.assertAlmostEqual(alone / runs / 6, a.LEVEL, delta=0.004)


class Decision(unittest.TestCase):
    def test_reading(self):
        for name, example in EXAMPLE.items():
            self.assertEqual(a.reading(example), name)
            self.assertEqual(a.reading(interval(-example.high, -example.low)), name)

    def test_the_margin_itself_is_not_inside(self):
        self.assertEqual(a.reading(interval(-0.001, 0.005)), "UNRESOLVED")
        self.assertEqual(a.reading(interval(0.001, 0.005)), "PRESENT")
        self.assertEqual(a.reading(interval(0.005, 0.01)), "PRESENT")
        self.assertEqual(a.reading(interval(0, 0.004)), "ABSENT")

    def test_equivalence_and_change(self):
        q1 = {name: a.answer_equivalence(name) for name in EXAMPLE}
        self.assertEqual(q1, {
            "ABSENT": "EQUIVALENT", "SMALL": "EQUIVALENT", "LARGE": "NOT EQUIVALENT",
            "PRESENT": "INCONCLUSIVE", "UNRESOLVED": "INCONCLUSIVE",
        })
        self.assertEqual({name: a.answer_change(i) for name, i in EXAMPLE.items()}, {
            "ABSENT": "NO CHANGE THAT MATTERS", "SMALL": "A CHANGE BELOW THE MARGIN, higher",
            "LARGE": "A CHANGE THAT MATTERS, lower", "PRESENT": "A CHANGE OF UNRESOLVED SIZE, higher",
            "UNRESOLVED": "INCONCLUSIVE",
        })

    def test_partner(self):
        for (x, one), (y, two) in itertools.product(EXAMPLE.items(), repeat=2):
            answer = a.answer_partner(one, two)
            if "UNRESOLVED" in (x, y):
                self.assertEqual(answer, "INCONCLUSIVE")
            else:
                start = {
                    (True, True): "NEITHER", (True, False): "SHARED HISTORY", (False, True): "PARTNERS MATTER",
                    (False, False): "BOTH COUNT",
                }[x == "ABSENT", y == "ABSENT"]
                self.assertTrue(answer.startswith(start), (x, y, answer))
        self.assertEqual(
            a.answer_partner(EXAMPLE["LARGE"], EXAMPLE["SMALL"]), "BOTH COUNT: answering lower, history higher"
        )

    def test_similarity(self):
        self.assertEqual(a.answer_similarity(interval(0.1, 0.2), 200, 200), "SIMILAR MOODS CARRY MORE")
        self.assertEqual(a.answer_similarity(interval(-0.2, -0.1), 200, 200), "SIMILAR MOODS CARRY LESS")
        for args in ((interval(-0.1, 0.2), 999, 999), (interval(0.1, 0.2), 199, 999), (interval(0.1, 0.2), 999, 199)):
            self.assertEqual(a.answer_similarity(*args), "INCONCLUSIVE")

    def test_expected(self):
        self.assertEqual(a.answer_expected(interval(-2, -1), "negative"), "as expected")
        self.assertEqual(a.answer_expected(interval(1, 2), "negative"), "not as expected")
        self.assertEqual(a.answer_expected(interval(-1, 2), "negative"), "inconclusive")
        self.assertEqual(a.answer_expected(interval(1, 2), None), "higher")
        self.assertEqual(a.answer_expected(EXAMPLE["SMALL"], "inside"), "as expected")
        self.assertEqual(a.answer_expected(EXAMPLE["LARGE"], "inside"), "not as expected")
        self.assertEqual(a.answer_expected(EXAMPLE["PRESENT"], "inside"), "inconclusive")


class Planted(unittest.TestCase):
    """An effect put in the numbers comes out as the answer."""

    def answers(self, **planted):
        return a.analyse(invent(np.random.default_rng(5), **planted))

    def test_each_contrast_takes_its_two_arms(self):
        shift = {"off": 0.01, "exact": 0.02, "graded": 0.04, "shuffled": 0.08, "replay": 0.16}
        found = self.answers(shift=shift, spread=1e-9)["contrasts"]
        estimates = [round(i.estimate, 6) for i in found.values()]
        self.assertEqual(estimates, [0.01, 0.03, -0.04, -0.12, 0.08])

    def test_nothing(self):
        found = self.answers(near=0.01)
        self.assertEqual(list(found["answers"].values()), [
            "EQUIVALENT", "NO CHANGE THAT MATTERS", "NO CHANGE THAT MATTERS", "NEITHER CHANGES BEHAVIOUR BY THE MARGIN",
            "INCONCLUSIVE",
        ])
        self.assertTrue(found["gate"])

    def test_answering(self):
        found = self.answers(shift={"graded": -0.02})["answers"]
        self.assertEqual(found["Q2"], "A CHANGE THAT MATTERS, lower")
        self.assertEqual(found["Q3"], "A CHANGE THAT MATTERS, lower")
        self.assertEqual(found["Q4"], "PARTNERS MATTER BECAUSE THEY ANSWER, lower")
        self.assertEqual(found["Q5"], "SIMILAR MOODS CARRY MORE")

    def test_history(self):
        found = self.answers(shift={"graded": 0.02, "replay": 0.02})["answers"]
        self.assertEqual(found["Q4"], "SHARED HISTORY IS ENOUGH, higher")

    def test_opposite_parts_hide_each_other(self):
        found = self.answers(shift={"replay": 0.02})["answers"]
        self.assertEqual(found["Q3"], "NO CHANGE THAT MATTERS")
        self.assertEqual(found["Q4"], "BOTH COUNT: answering lower, history higher")

    def test_exact_rule(self):
        self.assertEqual(self.answers(shift={"exact": 0.02})["answers"]["Q1"], "NOT EQUIVALENT")
        self.assertEqual(self.answers(shift={"exact": 0.005})["answers"]["Q1"], "INCONCLUSIVE")

    def test_gate(self):
        for share, passed in ((0.05, False), (0.3, True), (0.8, False)):
            table = invent(np.random.default_rng(6), share=share)
            self.assertEqual(a.analyse(table)["gate"], passed)
            answers = [line for line in a.report(table) if re.match(r"  Q\d  [A-Z]", line)]
            self.assertEqual(sum("INCONCLUSIVE about similarity" in line for line in answers), 0 if passed else 4)
            self.assertNotIn("about similarity", answers[0])
        table = invent(np.random.default_rng(6))
        table["off"]["eligible_share"] += 0.5  # one arm alone is enough to fail
        self.assertFalse(a.analyse(table)["gate"])

    def test_too_few_pairs(self):
        table = invent(np.random.default_rng(7))
        for what in ("pairs", "sum"):
            table["graded"][f"moved_{what}_far"][:] = 0
        found = a.analyse(table)
        self.assertEqual((found["moved"], found["answers"]["Q5"]), (None, "INCONCLUSIVE"))
        self.assertTrue(any("fewer than 200" in line for line in a.report(table)))


class Validity(unittest.TestCase):
    """A small invented run, whole and then damaged in every way that prereg.md forbids."""

    SEEDS = tuple(range(1, 65))

    def setUp(self):
        self.table = invent(np.random.default_rng(8), 64)
        self.lines = lines_of(self.table)

    def run_main(self, lines, change=lambda shards: shards, here=HERE):
        mine = lambda first: [x for x in lines[1:] if first <= int(x.split(",")[0]) < first + 32]
        cut = lambda first: "\n".join([lines[0], *mine(first)]) + "\n"
        shard = lambda first, node, role: {
            "first_seed": first, "last_seed": first + 31, "node": node, "role": role,
            "sha256": hashlib.sha256(cut(first).encode()).hexdigest(),
        }
        shards = change([shard(1, "one", "main"), shard(33, "two", "main"), shard(1, "two", "repeat")])
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as out:
            rows, listing = Path(folder) / "seeds.csv", Path(folder) / "shards.csv"
            rows.write_text("\n".join(lines) + "\n")
            with open(listing, "w", newline="") as file:
                writer = csv.DictWriter(file, shards[0])
                writer.writeheader()
                writer.writerows(shards)
            code = a.main(rows, listing, here, self.SEEDS)
        return code, out.getvalue()

    def refused(self, lines, why, change=lambda shards: shards):
        code, out = self.run_main(lines, change)
        self.assertEqual(code, 1, why)
        self.assertIn(why, out)
        # No number of the experiment leaks from a run without a verdict.
        self.assertNotRegex(out, r"\d\.\d|Q\d|PRIMARY|ANSWERS")

    def test_whole(self):
        code, out = self.run_main(self.lines)
        self.assertEqual(code, 0, out)
        for title in ("GATE", "PRIMARY", "ANSWERS", "SECONDARY", "DESCRIPTIVE"):
            self.assertIn(title, out)

    def test_the_table_survives_the_file(self):
        shuffled = [self.lines[0], *np.random.default_rng(9).permutation(self.lines[1:])]
        table, problems = a.read(shuffled, self.SEEDS)
        self.assertEqual(problems, [])
        for arm in a.ARMS:
            for metric, values in self.table[arm].items():
                np.testing.assert_array_equal(table[arm][metric], values)

    def test_missing(self):
        self.refused([x for x in self.lines if not x.startswith("7,")], "1 seeds without hostile_share in off")
        self.refused([x for x in self.lines if ",replay," not in x], "64 seeds without hostile_share in replay")
        for metric in a.REQUIRED:
            lines = [x for x in self.lines if not x.startswith(f"7,graded,{metric},")]
            self.refused(lines, f"1 seeds without {metric} in graded")
        self.refused(self.lines[:1], "seeds without")

    def test_a_missing_descriptive_metric_is_no_reason(self):
        lines = [x for x in self.lines if ",dose_sum_" not in x]
        self.assertEqual(self.run_main(lines)[0], 0)

    def test_added_or_repeated(self):
        self.refused(self.lines + ["65,off,hostile_share,0.2"], "1 rows of a seed or arm that was not planned")
        self.refused(self.lines + ["7,loud,hostile_share,0.2"], "1 rows of a seed or arm that was not planned")
        self.refused(self.lines + [self.lines[5]], "1 values given twice")

    def test_damaged(self):
        unread = "cannot be read"
        for value, why in (("nan", "not finite"), ("inf", "not finite"), ("x", unread), ("0.1,2", unread)):
            self.refused([self.lines[0], f"1,off,hostile_share,{value}", *self.lines[2:]], why)
        self.refused(["seed,world,arm,metric,value", *self.lines[1:]], "the header")

    def test_a_wound_that_reaches_who_cannot_hear(self):
        for arm in a.DEAF:
            for metric in a.CAUSED:
                table = {k: dict(v) for k, v in self.table.items()}
                table[arm][metric] = np.where(np.arange(64) == 3, 1e-300, table[arm][metric])
                self.refused(lines_of(table), f"1 seeds where a wound changed {metric} in {arm}")

    def test_impossible_pairs(self):
        self.assertEqual(sum(self.table["graded"][f"moved_pairs_{band}"][3] for band in a.BANDS), 7)
        whole = self.table["graded"]["moved_pairs_far"][3]
        for value in (whole + 1, 0.5, -1.0):
            self.table["graded"]["moved_pairs_far"][3] = value
            self.refused(lines_of(self.table), "impossible number of pairs in graded")

    def test_shards(self):
        def other_bytes(shards):
            shards[2]["sha256"] = "0" * 64
            return shards

        self.refused(self.lines, "repeated shard 1 is not identical", other_bytes)
        self.refused(self.lines, "no repeated shard ran on one", lambda shards: shards[:2])
        self.refused(self.lines, "do not cover every seed once", lambda shards: [shards[0], shards[2]])
        self.refused(self.lines, "do not cover every seed once", lambda shards: shards + [shards[1]])

    def test_another_prereg(self):
        with tempfile.TemporaryDirectory() as folder:
            here = Path(folder)
            (here / "confirmatory").mkdir()
            (here / "confirmatory/ORDER.txt").write_text((HERE / "confirmatory/ORDER.txt").read_text())
            (here / "prereg.md").write_text(PREREG.replace("Margin: 0.005", "Margin: 0.009"))
            code, out = self.run_main(self.lines, here=here)
        self.assertEqual(code, 1)
        self.assertIn("prereg.md is not the text in ORDER.txt", out)
        self.assertNotIn("PRIMARY", out)


if __name__ == "__main__":
    unittest.main(verbosity=1)
