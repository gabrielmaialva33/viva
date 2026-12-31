# 4. Experiments

> **Correction, December 2026.** The first version of this section had numbers that no log, script or commit in the repository supports, and some of them contradict the code. They were withdrawn; Section 4.5 lists them. Everything else on this page was run again from the git history. The runs were not preregistered.

## 4.1 Setup

| | Trainer A: NEAT (QD v6) | Trainer B: fixed network (QD v10) |
|---|---|---|
| Source | commit `75ee4b6` | parent of commit `ac23d77` |
| Physics | Jolt | 2D solver in Rust |
| Population | 100 | 100 |
| Generations | 100 | 300 |
| Shots per episode | 3 | 3 |
| Seeds | 42 | 42 and 1 to 9 |

The machine has an Intel Core i9-13900K (24 cores, 32 threads), 32 GB of RAM and an NVIDIA RTX 4090, with Arch Linux, Gleam 1.20.0 and Erlang/OTP 28. The old trainers were changed only where they no longer compiled, to accept a seed, and to evaluate genomes side by side. [patch.py](../reproduce/patch.py) has every change.

To run it all again:

```bash
make burn jolt
docs/research/viva-qd/reproduce/run.sh fixed
docs/research/viva-qd/reproduce/run.sh neat
docs/research/viva-qd/reproduce/run.sh throughput
```

## 4.2 Fixed Network

Ten seeds, 300 generations. Values are mean ± standard deviation.

| Condition | Episodes | Distinct random networks | Coverage | Best fitness | QD-Score |
|-----------|----------|--------------------------|----------|--------------|----------|
| As written | up to 36,540 | 1,595 at most | 56.9% ± 4.0 | 59.5 ± 10.6 | 874 ± 67 |
| Without NES | 30,100 | 1,595 | 56.9% ± 4.0 | 59.5 ± 10.6 | 864 ± 72 |
| Random search, distinct networks | 30,100 | 30,000 | **80.0% ± 1.5** | **71.6 ± 5.6** | **2,537 ± 81** |

**The gradient step did nothing visible.** With and without NES, coverage and best fitness were identical in all ten seeds. Only the QD-Score moved, by 1.2% on average.

**The random search repeated itself.** Network *i* of generation *g* used the seed `s + 1000i + 5000g`. Network 5 of one generation is therefore network 0 of the next, and 95 of every 100 networks had already been evaluated. Spacing the generations by 100,000 instead of 5,000 fixes it. Coverage then rose in every seed, by 23 points on average.

The perturbations of NES are not reproducible between runs, so the QD-Score of the first row changes slightly each time. The other two rows are deterministic. Raw data: [fixed_net.csv](../reproduce/fixed_net.csv).

## 4.3 NEAT

One run with seed 42:

| Generation | Best fitness | Coverage | QD-Score |
|------------|--------------|----------|----------|
| 0 | 39.0 | 6% | 69 |
| 10 | 70.0 | 30% | 862 |
| 25 | 80.0 | 43% | 1,678 |
| 50 | 80.0 | 52% | 2,052 |
| 75 | 80.0 | 55% | 2,332 |
| 100 | 80.0 | 57% | 2,611 |

The final grid has 57 elites with a mean fitness of 45.8 and a median of 47.0. The message of the original commit reports 90.0, 41% and 1,587 for the same settings. Jolt was rebuilt since then, and the log of that run was not kept, so we cannot tell where the difference comes from.

This is a single run and there is no random baseline for it. It shows that the trainer works, not that NEAT is better than something else. Raw data: [neat.csv](../reproduce/neat.csv).

## 4.4 Throughput

Episodes per second through the native call of trainer B. An episode is three shots, each with a forward pass of the network. The time includes converting the weights from Erlang lists. Values are the median of five trials, with the lowest and highest in parentheses.

| Batch | 32 threads | 1 thread |
|-------|------------|----------|
| 100 | 31,407 (26,820 – 52,780) | 22,209 (17,249 – 22,954) |
| 500 | 42,984 (34,050 – 52,118) | 33,505 (22,626 – 36,212) |
| 1,000 | 68,946 (63,451 – 77,414) | 28,176 (27,840 – 28,607) |
| 2,000 | 68,143 (51,349 – 82,688) | 22,342 (22,081 – 26,985) |
| 4,800 | 63,855 (55,022 – 71,074) | 27,487 (27,216 – 27,543) |
| 8,000 | 55,967 (47,510 – 76,765) | 24,862 (24,813 – 25,527) |

Thirty-two threads gave only 1.3 to 3.0 times the speed of one. Converting 867 weights per network from lists is sequential, which is the likely limit. The machine was in normal use during the test, so the spread is wide. Raw data: [throughput.csv](../reproduce/throughput.csv).

This path does not use the GPU. The crate has CUDA kernels for the same physics, and its own benchmark reports them as faster than the CPU, but no trainer calls them, and we found no test that compares their results with the CPU's. We therefore report no GPU number.

## 4.5 Withdrawn Claims

| Earlier claim | What we found |
|---------------|---------------|
| 320,000 evaluations per second on an RTX 4090 | The evaluation runs on CPU threads. No record of the measurement exists. |
| 50,000x speedup over Python NEAT | The baseline has no script and no log. |
| QD v6: 57.9% coverage, 908.3 QD-Score and 92.8 best fitness in 50 generations | 57.9% is the coverage of QD v10 after 300 generations. It is 58 of 100 cells; the program cut the decimal instead of rounding it. We found no run with the other two numbers. |
| Comparison of five variants | No logs. Some values differ from the ones in the commit messages. |
| Fitness by behavior cluster | The averages of the clusters give 23.8, against 15.7 for the whole grid. |
| Recovery from a NIF crash in 12 ms | The trainers have no supervisor, and a crash in a NIF stops the virtual machine. |
| 27.6 billion evaluations in 24 hours | It is exactly 320,000 × 86,400, a calculation and not a measurement. |
| Comparison with CMA-ME and PGA-MAP-Elites | Different tasks and hardware, with no source for the numbers. |
