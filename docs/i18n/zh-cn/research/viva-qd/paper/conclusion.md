# 5. 讨论与结论

## 5.1 讨论

### 5.1.1 有基线就能发现问题

固定网络训练器看起来在正常工作：覆盖率上升，日志在探索和梯度步骤之间交替，最终网格填充过半。但预算相同的随机搜索表现更好。这个比较只需几秒钟，本应在对方法作出任何论断之前完成。

### 5.1.2 为什么 NES 没有作用

我们没有确定原因。代码中有三个细节限制了它：每个 NES 阶段取网格中的前十个精英，而不是最好的十个或随机的十个；只有当适应度上升且行为几乎不变时，才接受一步；奖励在球落袋时才跳变，所以 16 个小扰动往往得到相同的分数。

### 5.1.3 Gleam 与原生代码

作为构建系统的方式，这种划分是可行的。搜索逻辑写在一个可读的 Gleam 模块中，一次原生调用即可评估整个种群。代价在边界上：权重以列表形式通过边界，增加线程几乎没有帮助。下一步应当尝试把权重保留在原生内存中。

### 5.1.4 局限

- 只有一项任务，且物理经过简化
- NEAT 训练器只有一个种子，也没有基线
- 两个训练器的适应度函数和物理不同，无法排出高下
- 我们不知道 100 个单元格中有多少是可以到达的
- 没有 GPU 结果

## 5.2 未来工作

- 用更多种子运行 NEAT 训练器，并与随机搜索和不带网格的 NEAT 比较
- 先用 CPU 物理核对 CUDA 内核，再把它们接入训练器
- 用二进制数据或原生句柄代替列表来传递权重
- 用同样的基线检验全息编码是否有帮助

## 5.3 结论

VIVA-QD 说明，质量-多样性搜索可以用 Gleam 编写，并在 Erlang 虚拟机上配合原生物理运行。它没有说明这种搜索优于随机：我们能够用多个种子测试的版本输给了随机搜索。本文的早期版本所作的论断远远超出了数据所能支持的范围。代码、脚本和原始数字现已公开，下一个论断可以接受检验。

---

## 致谢

本研究在巴西卡庞博尼图的 GATO-PC 上开展。我们感谢 Gleam 和 Erlang 社区提供的文档，并感谢 burn-rs 团队。

## 参考文献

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
