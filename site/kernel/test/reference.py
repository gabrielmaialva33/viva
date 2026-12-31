#!/usr/bin/env -S uv run --quiet --with gmpy2==2.3.2 python
"""`src/math.rs` against MPFR, which rounds correctly at any precision.

    test/reference.py                    random numbers, about a minute
    test/reference.py exp.wc log.wc      also the hardest cases known, from CORE-MATH (src/binary64/{exp,log}/*.wc)
    test/reference.py --write            only write test/math.txt, which every runtime has to repeat

Build the native library first: cargo build --release --manifest-path site/kernel/Cargo.toml
"""

import ctypes
import math
import os
import random
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gmpy2

HERE = Path(__file__).resolve().parent
LIBRARY = HERE.parent / "target/release/libviva_kernel.so"
WORKERS = min(8, os.cpu_count() or 1)
RANDOM = 1_500_000  # numbers per worker
SWEEP = 1_000_000
MASK = 0xFFFFFFFF

gmpy2.set_context(gmpy2.ieee(64))


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def double(b):
    return struct.unpack("<d", struct.pack("<Q", b))[0]


def exact(name, x):
    """The nearest double, NaN with the bits that math.rs gives it."""
    if name == "log" and x == 0:
        return -math.inf
    y = float(getattr(gmpy2, name)(gmpy2.mpfr(x)))
    return y if y == y else double(0x7FF8000000000000)


# The same numbers in engine.mjs and in src/engine_test.rs.
def words(state=0):
    while True:
        state = (state + 0x9E3779B9) & MASK
        t = ((state ^ state >> 16) * 0x21F0AAAD) & MASK
        t = ((t ^ t >> 15) * 0x735A2D97) & MASK
        yield t ^ t >> 15


def sweep(name, count):
    source = words()
    for i in range(count):
        high, low = next(source), next(source)
        u = ((high >> 5) * 67108864 + (low >> 6)) / 9007199254740992
        if name == "exp":
            yield (u - 0.5) * 2.0 ** (i % 12)
            continue
        kind = i % 8
        if kind < 3:
            yield u
        elif kind == 3:
            yield 1 + (u - 0.5) / 2.0 ** ((i >> 3) % 32)
        else:
            yield u * (2.0**-1040, 2.0**1000, 8.0, 1024.0)[kind - 4]


def digest(values):
    a, b = 0x811C9DC5, 0x9747B28C
    for value in values:
        whole = bits(value)
        for word in (whole & MASK, whole >> 32):
            a = ((a ^ word) * 0x01000193) & MASK
            a ^= a >> 13
            b = ((b ^ word) * 0x5BD1E995) & MASK
            b ^= b >> 15
    return f"{a:08x}{b:08x}"


def special(name):
    edges = [0.0, -0.0, math.inf, -math.inf, math.nan, 1.0, -1.0, 5e-324, 2.2250738585072014e-308, 1.7976931348623157e308]
    if name == "exp":
        edges += [709.782712893384, 709.7827128933841, -745.1332191019411, -745.1332191019412, -708.3964185322641, 708.0, -708.0]
        edges += [s * 2.0**-n for n in (30, 52, 53, 54, 55) for s in (1, -1)]
        edges += [k * math.log(2) / 128 / 2 for k in range(-9, 10)]
        edges += [-0.1 / 600.0]  # `fade`
        edges += [float.fromhex("-0x1.447d87f027b5ep+6")]  # wrong with half the bound in math.rs
    else:
        edges += [2.2250738585072009e-308, 2.0, 0.5, 0.6875, 1.375, 1 - 2.0**-52]
        edges += [256 / (n + 0.5) for n in (186, 255, 256, 371)]
    near = [v for e in edges if math.isfinite(e) for v in (math.nextafter(e, -math.inf), math.nextafter(e, math.inf))]
    return sorted({bits(x) for x in edges + near})


# From CORE-MATH's lists, the nearest to the middle of two doubles in each range. Without them the integers would hardly run.
def hardest(name, paths, count):
    distance = {}
    with gmpy2.context(precision=400):
        for x in cases(name, paths):
            if not 2.0**-50 < abs(x) < math.inf or x == 1:
                continue
            y = getattr(gmpy2, name)(gmpy2.mpfr(x))
            m = gmpy2.frexp(y)[1]
            tail = gmpy2.frac(abs(m) * gmpy2.mpfr(2) ** 53)
            distance[x] = abs(tail - 0.5)
    return sorted(bits(x) for x in sorted(distance, key=distance.get)[:count])


def cases(name, paths):
    for path in paths:
        if Path(path).name.startswith(name):
            for line in Path(path).read_text().splitlines():
                if line and not line.startswith("#"):
                    yield float.fromhex(line.replace("snan", "nan"))


def write(paths):
    lines = [
        "# exp and log, correctly rounded by MPFR: test/reference.py --write exp.wc log.wc. Bits in hexadecimal.",
        "# A sweep is the digest of many answers. The inputs are in reference.py.",
    ]
    for name in ("exp", "log"):
        chosen = special(name) + hardest(name, paths, 200)
        lines += [f"{name} {x:016x} {bits(exact(name, double(x))):016x}" for x in dict.fromkeys(chosen)]
        lines += [f"{name}-sweep {SWEEP} {digest(exact(name, x) for x in sweep(name, SWEEP))}"]
    (HERE / "math.txt").write_text("\n".join(lines) + "\n")
    print(f"math.txt: {len(lines) - 2} lines")


def numbers(name, seed, count):
    """Every size of double, and the ranges the souls use."""
    draw = random.Random(f"{name}{seed}")
    for i in range(count):
        kind = i % 4
        if name == "exp":
            if kind == 0:
                yield -0.5 * draw.uniform(0, 3.66) ** 2  # the edges of the ziggurat
            elif kind == 1:
                yield draw.uniform(-40, 40)  # leaving, and trust
            elif kind == 2:
                yield draw.uniform(-746, 710)
            else:
                yield draw.choice((1, -1)) * 2.0 ** draw.uniform(-56, 9.5)
        elif kind < 2:
            yield draw.getrandbits(53) * 2.0**-53  # the tail of the ziggurat
        elif kind == 2:
            yield double(draw.randrange(1, 0x7FF0000000000000))
        else:
            yield 1 + draw.choice((1, -1)) * 2.0 ** draw.uniform(-52, -1.01)


def compare(name, xs, tally):
    library = ctypes.CDLL(str(LIBRARY))
    ours = getattr(library, f"math_{name}")
    ours.restype, ours.argtypes = ctypes.c_double, [ctypes.c_double]
    system = getattr(math, name)
    for x in xs:
        want = exact(name, x)
        got = ours(x)
        tally[0] += 1
        if bits(got) != bits(want):
            tally[1] += 1
            if tally[1] < 4:
                print(f"{name}({x.hex()}) = {got.hex()}, MPFR {want.hex()}", file=sys.stderr)
        if math.isfinite(want) and want and x > (0 if name == "log" else -math.inf):
            tally[2] += system(x) != want
    return tally


def job(args):
    name, seed, paths, part = args
    if part is None:
        return name, "random", compare(name, numbers(name, seed, RANDOM), [0, 0, 0])
    mine = (x for i, x in enumerate(cases(name, paths)) if i % WORKERS == part)
    return name, "hardest", compare(name, (s for x in mine for s in ((x, -x) if name == "exp" else (x,))), [0, 0, 0])


def main(paths):
    work = [(name, seed, paths, None) for name in ("exp", "log") for seed in range(WORKERS // 2)]
    work += [(name, 0, paths, part) for name in ("exp", "log") for part in range(WORKERS) if paths]
    total = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for name, kind, tally in pool.map(job, work):
            sums = total.setdefault((name, kind), [0, 0, 0])
            for i, n in enumerate(tally):
                sums[i] += n
    for (name, kind), (count, wrong, system) in total.items():
        print(f"{name}, {kind}: {count} numbers, {wrong} not the nearest double (libm of this system: {system})")
    return any(wrong for _, wrong, _ in total.values())


if __name__ == "__main__":
    arguments = sys.argv[1:]
    if arguments[:1] == ["--write"]:
        write(arguments[1:])
    else:
        sys.exit(main(arguments))
