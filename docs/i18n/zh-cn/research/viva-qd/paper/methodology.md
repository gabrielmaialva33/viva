# 3. 方法

## 3.1 系统架构

系统有两层正在使用，还有一层尚未接入：

```
Gleam on the Erlang VM   grid, selection, NEAT mutations, logging
        |
        v  native call (NIF, through Rustler)
Rust on the CPU          physics, fixed-network forward pass, fitness
        |
        v  not called by either trainer
CUDA                     batched networks, physics kernels, HRR
```

只有在 OTP 监督者之下启动的进程，失败后才会被重启。这两个训练器作为普通程序运行，没有监督。Rustler 会把 Rust 的 panic 转换为 Erlang 错误，但原生库内部的崩溃（例如非法内存访问）会使整个虚拟机停止。

## 3.2 网格

两个训练器都使用 10 x 10 的网格和两个行为描述符：

- **维度 0**：击球角度。NEAT 训练器使用所选的角度；固定网络训练器使用母球最终位置相对球台中心的方向。
- **维度 1**：散布比例，即移动过的球所占的比例。

```
Algorithm 1: MAP-Elites Update
Input: grid G, genome g, fitness f, behavior b
Output: updated grid G

1. cell <- behavior_to_cell(b, G.size)
2. if cell is empty or f > G[cell].fitness:
3.     G[cell] <- Elite(g, f, b)
4. return G
```

三个数字概括一个网格：**覆盖率**，即已填充单元格的比例；**最佳适应度**；以及 **QD-Score**，即所有精英适应度之和。适应度可以为负，因此新填充一个单元格可能使 QD-Score 下降。

## 3.3 训练器 A：NEAT（QD v6）

网络从 8 个输入和 3 个输出开始，通过变异增长。每一代从网格的精英中产生 100 个后代。新颖性权重在 100 代内从 0.6 降到 0.2，决定有多少亲本取自随机单元格；其余的取自最好的五个。NEAT 在这里只提供基因组和变异：没有交叉，也没有物种划分。

| 变异 | 比率 |
|----------|------|
| 改变权重 | 0.8 |
| 添加连接 | 0.05 |
| 添加节点 | 0.03 |

每十代有一个利用阶段，为每个精英生成十个变异体，并保留适应度最高的一个。原本的设计是进行五轮，但代码丢弃了每一轮新产生的变异体，又重新评估同样的十个。物理仿真使用 Jolt，每个回合一个世界。

## 3.4 训练器 B：固定网络（QD v10）

网络各层有 8、32、16 和 3 个单元，共 867 个权重。每一代随机进入两个阶段之一：

- **探索（70%）**：评估 100 个随机权重的网络，并尝试放入网格。
- **NES（30%）**：十个精英各走一步自然进化策略，由 16 个扰动估计得出。

`burn_physics.evaluate_episodes` 接收整个种群，返回适应度和行为。在内部，Rust 用 Rayon 在 CPU 线程上并行仿真各个回合，使用一个小型二维求解器。

## 3.5 全息表示

仓库中还有 HoloMAP，它是一种把基因组编码为 8,192 维全息约化表示（Plate, 1995）的网格，以及一个用于循环卷积的 GPU 库。本文测量的两个训练器都没有使用它们，因此本文不对其价值作任何论断。

## 3.6 领域规格

### 3.6.1 状态（8 个输入）

| 输入 | 范围 | 描述 |
|-------|-------|-------------|
| cue_x, cue_z | [-1, 1] | 母球位置 |
| target_x, target_z | [-1, 1] | 目标球位置 |
| pocket_angle | [-1, 1] | 到最佳球袋的角度，除以 pi |
| pocket_dist | [-1, 1] | 到该球袋的距离 |
| target_value | [-1, 1] | 目标球的分值 |
| balls_left | [-1, 1] | 仍在球台上的球 |

### 3.6.2 适应度

一个回合把三次击球的奖励相加。对训练器 B：

```
+20 if the target ball is pocketed
+10 for each other ball pocketed
-15 if the cue ball is pocketed
 -3 if nothing is pocketed
 +0 to +5 for a cue ball near the center
```

训练器 A 的思路相同，但另外奖励接近目标球和连续进球，因此两个训练器的适应度不能相互比较。
