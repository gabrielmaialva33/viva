# 3. 方法

## 3.1 系统架构

VIVA-QD 采用分层架构，在四个技术栈之间分离关注点：

```
+------------------------------------------------------------------+
||                         GLEAM (Application Layer)                 |
||   - Type-safe NEAT genome representation                         |
||   - QD algorithm orchestration (MAP-Elites, selection)           |
||   - Behavioral descriptor extraction                              |
+------------------------------------------------------------------+
                              |
                              v
+------------------------------------------------------------------+
||                     ERLANG/OTP (Supervision Layer)                |
||   - Process supervision (let-it-crash philosophy)                |
||   - Parallel genome evaluation scheduling                         |
||   - Resource management and backpressure                          |
+------------------------------------------------------------------+
                              |
                              v
+------------------------------------------------------------------+
||                     RUST NIFs (Native Bridge)                     |
||   - Zero-copy tensor marshalling                                  |
||   - Thread-safe GPU context management                            |
||   - cuFFT wrapper for HRR operations                              |
+------------------------------------------------------------------+
                              |
                              v
+------------------------------------------------------------------+
||                        CUDA (Compute Layer)                       |
||   - Batched neural network forward pass (burn-rs)                |
||   - Circular convolution via cuFFT                                |
||   - Custom kernels for complex multiplication                     |
+------------------------------------------------------------------+
```

### 3.1.1 Gleam 实现

Gleam 在 Erlang BEAM 上提供静态类型，从而支持：

```gleam
/// Genome representation with innovation tracking
pub type Genome {
  Genome(
    id: Int,
    nodes: List(NodeGene),
    connections: List(ConnectionGene),
    fitness: Float,
    adjusted_fitness: Float,
    species_id: Int,
  )
}

/// Connection gene with historical marking
pub type ConnectionGene {
  ConnectionGene(
    in_node: Int,
    out_node: Int,
    weight: Float,
    enabled: Bool,
    innovation: Int,  // Historical marking for crossover
  )
}
```

### 3.1.2 Rust NIF 接口

原生接口向 Gleam 暴露 GPU 操作：

```rust
#[rustler::nif(schedule = "DirtyCpu")]
fn glands_bind(
    resource: ResourceArc<GlandsResource>,
    a: Vec<f32>,
    b: Vec<f32>,
) -> Result<Vec<f32>, String> {
    // GPU-accelerated circular convolution
    if let Some(ref gpu) = resource.hrr_gpu {
        gpu.lock()?.bind(&a, &b)
    } else {
        resource.hrr_cpu.lock()?.bind(&a, &b)
    }
}
```

## 3.2 HoloMAP-Elites 算法

HoloMAP-Elites 使用全息约化表示进行基因组编码，扩展了 MAP-Elites。

### 3.2.1 全息基因组编码

每个基因组都被投影到 8192 维 HRR 空间：

1. **权重提取**：提取所有连接权重作为特征向量
2. **投影**：乘以正交投影矩阵（4096 x 8192）
3. **归一化**：进行 L2 归一化，映射到单位球面

```
HRR_vector = normalize(W_proj * flatten(genome_weights))
```

### 3.2.2 行为描述符提取

行为描述符从 HRR 向量的前 N 个维度中提取：

```gleam
pub fn hrr_to_behavior(hrr_vector: List(Float), dims: Int) -> Behavior {
  let features = list.take(hrr_vector, dims)
  novelty.behavior_from_features(features)
}
```

对于基准领域，我们使用 2D 描述符：
- **维度 0**：平均击球角度（归一化）
- **维度 1**：球体分散比率（运动多样性）

### 3.2.3 采用单元级精英保留的网格更新

```
Algorithm 1: HoloMAP-Elites Update
Input: grid G, genome g, fitness f, behavior b
Output: updated grid G'

1. cell <- behavior_to_cell(b, G.size)
2. if cell not in G.cells:
3.     G.cells[cell] <- Elite(g, f, b)
4. else if f > G.cells[cell].fitness:
5.     G.cells[cell] <- Elite(g, f, b)
6. return G
```

## 3.3 QD-NEAT 混合选择

我们引入一种解耦选择机制，将适应度评估与父代选择压力分离。

### 3.3.1 线性权重退火

新颖性权重 w 随代数线性衰减：

```
w(t) = w_initial - (t / T_anneal) * (w_initial - w_final)

where:
  w_initial = 0.7  (exploration-focused)
  w_final = 0.3    (exploitation-focused)
  T_anneal = 50    (annealing period)
```

### 3.3.2 基于档案的父代选择

父代选择以概率 w 从两个来源中抽取：

```
Algorithm 2: Decoupled Selection
Input: archive A, population P, novelty_weight w
Output: parent genome

1. r <- uniform_random(0, 1)
2. if r < w:
3.     // Diversity selection: random cell
4.     cell <- random_choice(A.occupied_cells)
5.     return A.cells[cell].genome
6. else:
7.     // Elite selection: best fitness
8.     elites <- sort_by_fitness(A.cells, descending=True)
9.     return tournament_select(elites[:5])
```

### 3.3.3 NEAT 变异算子

父代选择之后应用标准 NEAT 变异：

| 变异 | 速率 | 描述 |
|----------|------|-------------|
| 权重扰动 | 0.9 | 对现有权重施加高斯噪声 |
| 权重重置 | 0.05 | 用新的随机值替换权重 |
| 添加节点 | 0.03 | 用新的隐藏节点拆分现有连接 |
| 添加连接 | 0.05 | 在未连接的节点之间创建新连接 |
| 禁用连接 | 0.01 | 随机禁用一条连接 |

## 3.4 GPU 加速的评估流水线

### 3.4.1 批量神经网络前向传播

burn-rs 后端同时处理多个网络：

```rust
pub fn batch_forward(
    weights_batch: Vec<Vec<f32>>,
    inputs_batch: Vec<Vec<f32>>,
    architecture: Vec<usize>,
) -> Vec<Vec<f32>> {
    // Stack into tensors [batch, features]
    let weights_tensor = stack_weights(&weights_batch, &architecture);
    let inputs_tensor = Tensor::from_data(inputs_batch);

    // Batched matmul + activation
    for layer in architecture.windows(2) {
        inputs_tensor = inputs_tensor.matmul(&weights_tensor[layer])
            .relu();  // or sigmoid for output layer
    }

    inputs_tensor.into_data().to_vec()
}
```

### 3.4.2 cuFFT HRR 运算

HRR 绑定的循环卷积使用 cuFFT：

```rust
fn bind_gpu(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>, String> {
    // 1. Copy to GPU as complex
    cuda::memcpy_htod_sync(self.d_a, &to_complex(a))?;
    cuda::memcpy_htod_sync(self.d_b, &to_complex(b))?;

    // 2. Forward FFT
    cufft::exec_c2c(self.plan, self.d_a, self.d_a, CUFFT_FORWARD)?;
    cufft::exec_c2c(self.plan, self.d_b, self.d_b, CUFFT_FORWARD)?;

    // 3. Element-wise complex multiplication (custom kernel)
    self.complex_mul_kernel(false)?;

    // 4. Inverse FFT
    cufft::exec_c2c(self.plan, self.d_result, self.d_result, CUFFT_INVERSE)?;

    // 5. Copy back and extract real part
    cuda::memcpy_dtoh_sync(&mut result, self.d_result)?;
    Ok(extract_real(&result))
}
```

### 3.4.3 物理仿真批处理

Jolt Physics 集成支持并行仿真：

```gleam
// The loop for each genome. viva/lifecycle/burn_physics runs it for the whole population in one NIF call.
let results = list.map(genomes, fn(genome) {
  let env = environment.new()
  let episode = fitness.new_episode()

  list.fold(range(1, shots_per_episode), #(0.0, table, episode), fn(acc, _) {
    let inputs = encode_inputs(acc.1)
    let outputs = neat.forward(genome, inputs)
    let shot = decode_outputs(outputs)

    let #(fitness, new_table, new_ep) =
      fitness.evaluate(acc.1, shot, max_steps)

    #(acc.0 +. fitness, new_table, new_ep)
  })
})
```

## 3.5 领域规格

### 3.5.1 状态表示（8 个输入）

| 输入 | 范围 | 描述 |
|-------|-------|-------------|
| cue_x | [-1, 1] | 主对象 X 位置（归一化） |
| cue_z | [-1, 1] | 主对象 Z 位置（归一化） |
| target_x | [-1, 1] | 目标特征 X 位置 |
| target_z | [-1, 1] | 目标特征 Z 位置 |
| pocket_angle | [-1, 1] | 指向目标的角度特征（按 pi 归一化） |
| pocket_dist | [-1, 1] | 到目标特征的距离（归一化） |
| target_value | [-1, 1] | 映射到 [-1,1] 的标量目标值 |
| balls_left | [-1, 1] | 剩余目标对象（归一化） |

### 3.5.2 动作空间（3 个输出）

| 输出 | 范围 | 描述 |
|--------|-------|-------------|
| angle_adj | [0, 1] | 角度调整（已映射） |
| power | [0, 1] | 力度系数 |
| english | [0, 1] | 旋转系数 |

### 3.5.3 适应度函数

```
fitness = sum(shot_rewards) where:

shot_reward =
    25.0 * task_reward +
    10.0 * approach_bonus +
    5.0 * combo_bonus +
    -15.0 * if_scratch
```

接近奖励会奖励那些让母球更接近下一个目标的击球，从而实现多步规划。
