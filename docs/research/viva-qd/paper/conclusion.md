# 5. Discussion and Conclusion

## 5.1 Discussion

### 5.1.1 A baseline would have caught it

The fixed-network trainer looked like it was working: the coverage rose, the log alternated between exploration and gradient steps, and the final grid was more than half full. A random search with the same budget does better. That comparison takes seconds to run, and it should have come before any claim about the method.

### 5.1.2 Why NES had no effect

We did not isolate the cause. Three details of the code limit it: each NES phase picks the first ten elites of the grid, not the best or a random ten; a step is accepted only if the fitness rises and the behavior barely moves; and the reward changes in jumps, when a ball falls, so 16 small perturbations often see the same score.

### 5.1.3 Gleam and native code

The split worked as a way of building the system. The search logic fits in one readable Gleam module, and one native call evaluates a whole population. The cost is in the border: weights cross it as lists, and more threads barely help. Keeping the weights in native memory is the next thing to try.

### 5.1.4 Limitations

- One task, with a simplified physics
- One seed for the NEAT trainer, and no baseline for it
- Different fitness functions and physics in the two trainers, so they cannot be ranked
- We do not know how many of the 100 cells can be reached at all
- No GPU result

## 5.2 Future Work

- Run the NEAT trainer with more seeds, against random search and against NEAT without the grid
- Check the CUDA kernels against the CPU physics, then connect them to the trainer
- Pass weights as binaries or native handles instead of lists
- Test whether the holographic encoding helps, with the same baselines

## 5.3 Conclusion

VIVA-QD shows that a Quality-Diversity search can be written in Gleam and run on the Erlang virtual machine with native physics. It does not show that this search is better than chance: the version we could test with several seeds lost to random search. The earlier version of this paper claimed much more than its data allowed. The code, the script and the raw numbers are now public, so the next claim can be checked.

---

## Acknowledgments

This research was conducted at GATO-PC, Capao Bonito, Brazil. We thank the Gleam and Erlang communities for their documentation, and the burn-rs team.

## References

1. Cully, A., Clune, J., Tarapore, D., & Mouret, J. B. (2015). Robots that can adapt like animals. Nature, 521(7553), 503-507.

2. Eliasmith, C. (2013). How to build a brain: A neural architecture for biological cognition. Oxford University Press.

3. Fontaine, M. C., Togelius, J., Nikolaidis, S., & Hoover, A. K. (2020). Covariance matrix adaptation for the rapid illumination of behavior space. Proceedings of the 2020 Genetic and Evolutionary Computation Conference, 94-102.

4. Fontaine, M. C., & Nikolaidis, S. (2021). Differentiable quality diversity. Advances in Neural Information Processing Systems.

5. Gayler, R. W. (2003). Vector symbolic architectures answer Jackendoff's challenges for cognitive neuroscience. arXiv preprint cs/0412059.

6. Gravina, D., Khalifa, A., Liapis, A., Togelius, J., & Yannakakis, G. N. (2019). Procedural content generation through quality diversity. 2019 IEEE Conference on Games (CoG), 1-8.

7. Lehman, J., & Stanley, K. O. (2011). Abandoning objectives: Evolution through the search for novelty alone. Evolutionary computation, 19(2), 189-223.

8. Mouret, J. B., & Clune, J. (2015). Illuminating search spaces by mapping elites. arXiv preprint arXiv:1504.04909.

9. Plate, T. A. (1995). Holographic reduced representations. IEEE Transactions on Neural networks, 6(3), 623-641.

10. Rachkovskij, D. A. (2001). Representation and processing of structures with binary sparse distributed codes. IEEE Transactions on Knowledge and Data Engineering, 13(2), 261-276.

11. Stanley, K. O., & Miikkulainen, R. (2002). Evolving neural networks through augmenting topologies. Evolutionary computation, 10(2), 99-127.

12. Stanley, K. O., D'Ambrosio, D. B., & Gauci, J. (2009). A hypercube-based encoding for evolving large-scale neural networks. Artificial life, 15(2), 185-212.

13. Tang, Y., Tian, Y., & Ha, D. (2022). EvoJAX: Hardware-accelerated neuroevolution. arXiv preprint arXiv:2202.05008.

14. Vassiliades, V., Chatzilygeroudis, K., & Mouret, J. B. (2018). Using centroidal voronoi tessellations to scale up the multidimensional archive of phenotypic elites algorithm. IEEE Transactions on Evolutionary Computation.

15. Wang, H., Rahnamayan, S., & Wu, Z. (2013). Parallel differential evolution with self-adapting control parameters and generalized opposition-based learning for solving high-dimensional optimization problems. Journal of Parallel and Distributed Computing, 73(1), 62-73.
