# 1. Introduction

## 1.1 Motivation

Neuroevolution searches for neural networks by variation and selection instead of gradient descent. When selection looks only at fitness, the search often settles on one kind of solution. Quality-Diversity (QD) algorithms keep many kinds instead. MAP-Elites (Mouret & Clune, 2015), the best known of them, divides the space of behaviors into cells and keeps the fittest solution found in each cell.

QD needs many evaluations, so most recent systems run on GPUs with fixed network shapes. VIVA-QD asks a different question: how far can a QD search go when its logic is written in Gleam, on the Erlang virtual machine, with only the physics in native code?

## 1.2 Contributions

1. **Two trainers in Gleam**: one evolves network topology with NEAT and simulates with Jolt Physics; the other uses a fixed network and evaluates a whole population in one native call.
2. **A rerun from the git history**: a script restores each trainer at its original commit and prints the raw numbers. The CSV files are published with the paper.
3. **A negative result**: in the fixed-network trainer, the gradient step had no effect on coverage or best fitness, and a seeding error made the random search weaker than a plain one.
4. **A correction**: the claims of the earlier version that could not be traced to a run are listed and withdrawn in Section 4.5.

## 1.3 Problem Domain

The task is a simplified game of billiards with eight balls. A network sees the table and chooses a shot; one episode has three shots. The task needs:

- **Geometry**: finding the angle that sends a ball to a pocket
- **Planning**: leaving the cue ball in a good place for the next shot
- **Continuous control**: three outputs (angle, power and side spin)

## 1.4 Paper Organization

Section 2 reviews related work. Section 3 describes the two trainers. Section 4 presents the measurements and the corrections. Section 5 discusses them.
