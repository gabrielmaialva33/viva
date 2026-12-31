#!/usr/bin/env python3
"""The seeds of the confirmatory run and the node of each shard, as fixed in ../prereg.md.

plan.py            print the map as CSV
plan.py <node>     print the first seeds of the shards of one node, repeats last
"""
import sys

SIZE = 32
BLOCKS = (110_000, 210_000, 310_000)  # 960 seeds each
SHARDS = 30  # per block: the first 24 on gato, the last 6 on acer


def plan():
    rows = []
    for block in BLOCKS:
        for i in range(SHARDS):
            rows.append((block + i * SIZE, "gato" if i < 24 else "acer", "main"))
    # Shards measured again on the other node, to compare the two.
    rows += [(block + 24 * SIZE, "gato", "repeat") for block in BLOCKS]
    rows.append((BLOCKS[0], "acer", "repeat"))
    return rows


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(*(first for first, node, _ in plan() if node == sys.argv[1]))
    else:
        print("first_seed,last_seed,node,role")
        for first, node, role in plan():
            print(first, first + SIZE - 1, node, role, sep=",")
