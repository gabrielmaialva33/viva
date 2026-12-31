#!/usr/bin/env python3
"""Joins the shards of the confirmatory run and refuses an incomplete or inconsistent set.

merge.py <gato.json> <gato folder> <acer.json> <acer folder>

The JSON files are the answers of gato-cluster, whose stdout has one line per shard. Writes seeds.csv and shards.csv
beside this file. Prints no result of the experiment.
"""
import collections, csv, hashlib, json, math, pathlib, sys

from plan import SIZE, plan

HOSTS = {"gato": "gato-arch", "acer": "archlinux"}
HEADER = "seed,world,arm,metric,value"
WORLDS, ARMS = ("same", "swapped"), ("empty", "own", "other", "shuffled", "places")
METRICS = [
    "early_hostile_share", "early_harms_per_hour", "hostile_share", "late_hostile_share", "harms_per_hour",
    "deaths_per_hour", "mood", "early_deaths", "liberated", "inherited_memories",
]
here = pathlib.Path(__file__).parent


def check(condition, message):
    if not condition:
        sys.exit(f"NOT VALID: {message}")


shards, contents = {}, {}
for node, answer, folder in (("gato", *sys.argv[1:3]), ("acer", *sys.argv[3:5])):
    reply = json.loads(pathlib.Path(answer).read_text())
    check(reply["status"] == "done", f"{node} ended as {reply['status']}")
    for line in reply["stdout"].split():
        first, size, host, start, end, sha, manifest = line.split(",")
        first = int(first)
        check(host == HOSTS[node], f"shard {first} of {node} ran on {host}")
        check(int(size) == SIZE, f"shard {first} has {size} seeds")
        check((first, node) not in shards, f"shard {first} ran twice on {node}")
        data = (pathlib.Path(folder) / f"{first}.csv").read_bytes()
        check(hashlib.sha256(data).hexdigest() == sha, f"shard {first} of {node} changed after it was written")
        errors = (pathlib.Path(folder) / f"{first}.err").read_text()
        check(errors.strip() == "", f"shard {first} of {node} wrote to stderr: {errors[:200]}")
        shards[first, node] = (start, end, sha, manifest)
        contents[first, node] = data

planned = plan()
check({(f, n) for f, n, _ in planned} == set(shards), "the shards that ran are not the planned ones")
check(len({s[3] for s in shards.values()}) == 1, "the nodes did not run the same files")

by_first = collections.defaultdict(set)
for (first, _), (_, _, sha, _) in shards.items():
    by_first[first].add(sha)
different = [first for first, found in by_first.items() if len(found) > 1]
check(not different, f"the nodes disagree on shards {different}")
repeats = sorted(first for first, _, role in planned if role == "repeat")

lines = [HEADER]
for first in sorted(f for f, _, role in planned if role == "main"):
    node = next(n for f, n, role in planned if f == first and role == "main")
    shard = contents[first, node].decode().splitlines()
    check(shard[0] == HEADER, f"shard {first} has another header")
    seen = collections.defaultdict(list)
    for seed, world, arm, metric, value in csv.reader(shard[1:]):
        check(math.isfinite(float(value)), f"seed {seed} has the value {value}")
        seen[int(seed), world, arm].append(metric)
    expected = {(s, w, a) for s in range(first, first + SIZE) for w in WORLDS for a in ARMS}
    check(set(seen) == expected, f"shard {first} lacks or adds conditions")
    for (_, _, arm), found in seen.items():
        # Only the shuffled arm counts the memories whose place changed.
        wanted = METRICS + ["moved_memories"] * (arm == "shuffled")
        check(found == wanted, f"shard {first} lacks, adds or repeats metrics")
    lines += shard[1:]

seeds = {line.split(",", 1)[0] for line in lines[1:]}
wanted = {str(first + i) for first, _, role in planned if role == "main" for i in range(SIZE)}
check(seeds == wanted, "the seeds are not the planned ones")
(here / "seeds.csv").write_text("\n".join(lines) + "\n")
with open(here / "shards.csv", "w") as out:
    print("first_seed,last_seed,node,role,start,end,sha256,manifest_sha256", file=out)
    for first, node, role in planned:
        print(first, first + SIZE - 1, node, role, *shards[first, node], sep=",", file=out)
print(f"{len(seeds)} seeds, {len(lines) - 1} rows, {(len(lines) - 1) // len(seeds)} per seed")
print(f"{len(shards)} shards from one bundle; repeated on both nodes and identical: {repeats}")
