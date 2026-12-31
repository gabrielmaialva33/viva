# 3. Methodology

## 3.1 System Architecture

The system has two layers in use and one that is not connected yet:

```
Gleam on the Erlang VM   grid, selection, NEAT mutations, logging
        |
        v  native call (NIF, through Rustler)
Rust on the CPU          physics, fixed-network forward pass, fitness
        |
        v  not called by either trainer
CUDA                     batched networks, physics kernels, HRR
```

A failed process is restarted by an OTP supervisor only if it was started under one. The trainers run as ordinary programs, without supervision. Rustler turns a Rust panic into an Erlang error, but a crash inside a native library, such as an invalid memory access, stops the whole virtual machine.

## 3.2 The Archive

Both trainers use a 10 x 10 grid with two behavior descriptors:

- **Dimension 0**: hit angle. The NEAT trainer uses the angle of the shot; the fixed-network trainer uses the direction of the cue ball's final position, seen from the center of the table.
- **Dimension 1**: scatter ratio, the share of balls that moved.

```
Algorithm 1: MAP-Elites Update
Input: grid G, genome g, fitness f, behavior b
Output: updated grid G

1. cell <- behavior_to_cell(b, G.size)
2. if cell is empty or f > G[cell].fitness:
3.     G[cell] <- Elite(g, f, b)
4. return G
```

Three numbers summarize a grid: **coverage**, the share of filled cells; **best fitness**; and **QD-Score**, the sum of the fitness of every elite. Fitness can be negative, so a new cell can lower the QD-Score.

## 3.3 Trainer A: NEAT (QD v6)

Networks start with 8 inputs and 3 outputs and grow by mutation. Each generation creates 100 offspring from the elites of the grid. A novelty weight, which falls from 0.6 to 0.2 over 100 generations, sets the share of parents taken from random cells; the others come from the five best. NEAT is used only for its genome and its mutations: there is no crossover and no speciation.

| Mutation | Rate |
|----------|------|
| Change weights | 0.8 |
| Add connection | 0.05 |
| Add node | 0.03 |

Every ten generations, an exploitation phase makes ten mutants of each elite and keeps the fittest. It was meant to run five rounds, but the code discards each new round and evaluates the same ten mutants again. Physics runs in Jolt, one world per episode.

## 3.4 Trainer B: Fixed Network (QD v10)

The network has layers of 8, 32, 16 and 3 units, 867 weights in total. A generation is one of two phases, chosen at random:

- **Exploration (70%)**: 100 networks with random weights are evaluated and offered to the grid.
- **NES (30%)**: ten elites each take one step of Natural Evolution Strategies, estimated from 16 perturbations.

`burn_physics.evaluate_episodes` receives the whole population and returns fitness and behavior. Inside, Rust simulates the episodes in parallel on CPU threads with Rayon, using a small 2D solver.

## 3.5 Holographic Representations

The repository also has HoloMAP, a grid that encodes genomes as Holographic Reduced Representations (Plate, 1995) of 8,192 dimensions, and a GPU library for circular convolution. Neither trainer measured here uses them, so this paper makes no claim about their value.

## 3.6 Domain Specification

### 3.6.1 State (8 inputs)

| Input | Range | Description |
|-------|-------|-------------|
| cue_x, cue_z | [-1, 1] | Position of the cue ball |
| target_x, target_z | [-1, 1] | Position of the target ball |
| pocket_angle | [-1, 1] | Angle to the best pocket, divided by pi |
| pocket_dist | [-1, 1] | Distance to that pocket |
| target_value | [-1, 1] | Points of the target ball |
| balls_left | [-1, 1] | Balls still on the table |

### 3.6.2 Fitness

An episode adds up the reward of its three shots. For trainer B:

```
+20 if the target ball is pocketed
+10 for each other ball pocketed
-15 if the cue ball is pocketed
 -3 if nothing is pocketed
 +0 to +5 for a cue ball near the center
```

Trainer A uses the same idea with extra terms for approaching the target and for pocketing balls in sequence, so the fitness of the two trainers cannot be compared.
