# Abstract

**VIVA-QD: Quality-Diversity Neuroevolution on Erlang/OTP, Measured Again**

VIVA-QD evolves small neural networks that play a billiards task. It keeps the best network for each kind of behavior in a MAP-Elites grid. The search is written in Gleam and runs on the Erlang virtual machine; the physics runs in native libraries. This paper reruns two archived versions of the trainer from the git history and reports only what those runs show.

The first trainer evolves network topology with NEAT. In one run of 100 generations it filled 57 of 100 cells, with a best fitness of 80.0 and a QD-Score of 2,611. The second trainer uses a fixed network and simulates the whole population in one native call. Over ten seeds it filled 56.9 ± 4.0 cells. Removing its gradient step changed neither the coverage nor the best fitness in any seed. Its random search also repeated itself: a seeding error left at most 1,595 distinct random networks in a whole run. With distinct networks and the same budget, plain random search filled 80.0 ± 1.5 cells.

The native call evaluates 31,000 to 69,000 episodes per second on the CPU, depending on the batch size. An earlier version of this paper claimed 320,000 evaluations per second on a GPU and a 50,000x speedup. Nothing in the repository supports those claims, and they have been withdrawn.

**Keywords:** Quality-Diversity, NEAT, Neuroevolution, MAP-Elites, Reproducibility, Functional Programming, Erlang, Gleam
