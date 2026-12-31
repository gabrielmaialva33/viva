# VIVA-QD API 参考

## 模块索引

| 模块 | 描述 |
|--------|-------------|
| `viva/neural/neat` | NEAT 神经进化算法 |
| `viva/neural/holomap` | 采用 HRR 编码的 MAP-Elites |
| `viva/neural/novelty` | 行为描述符与新颖性 |
| `viva/neural/neat_hybrid` | 带有 Conv/Attention 模块的 NEAT |
| `viva/neural/glands` | GPU 加速的 HRR 运算 |
| `viva/lifecycle/burn_physics` | 旧版物理批量仿真辅助函数 |
| `viva/lifecycle/jolt` | Jolt Physics 引擎绑定 |

---

## viva/neural/neat

### 类型

#### `NodeType`
```gleam
pub type NodeType {
  Input
  Hidden
  Output
  Bias
}
```

#### `ActivationType`
```gleam
pub type ActivationType {
  Sigmoid
  Tanh
  ReLU
  Linear
}
```

#### `NodeGene`
```gleam
pub type NodeGene {
  NodeGene(id: Int, node_type: NodeType, activation: ActivationType)
}
```

#### `ConnectionGene`
```gleam
pub type ConnectionGene {
  ConnectionGene(
    in_node: Int,
    out_node: Int,
    weight: Float,
    enabled: Bool,
    innovation: Int,
  )
}
```

#### `Genome`
```gleam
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
```

#### `Species`
```gleam
pub type Species {
  Species(
    id: Int,
    members: List(Genome),
    representative: Genome,
    best_fitness: Float,
    stagnation: Int,
  )
}
```

#### `Population`
```gleam
pub type Population {
  Population(
    genomes: List(Genome),
    species: List(Species),
    generation: Int,
    innovation_counter: Int,
    node_counter: Int,
    innovation_history: Dict(#(Int, Int), Int),
  )
}
```

#### `NeatConfig`
```gleam
pub type NeatConfig {
  NeatConfig(
    population_size: Int,
    num_inputs: Int,
    num_outputs: Int,
    weight_mutation_rate: Float,
    weight_perturb_rate: Float,
    add_node_rate: Float,
    add_connection_rate: Float,
    disable_rate: Float,
    compatibility_threshold: Float,
    excess_coefficient: Float,
    disjoint_coefficient: Float,
    weight_coefficient: Float,
    survival_threshold: Float,
    elitism: Int,
    max_stagnation: Int,
  )
}
```

#### `FitnessResult`
```gleam
pub type FitnessResult {
  FitnessResult(genome_id: Int, fitness: Float)
}
```

#### `PopulationStats`
```gleam
pub type PopulationStats {
  PopulationStats(
    generation: Int,
    best_fitness: Float,
    avg_fitness: Float,
    num_species: Int,
    avg_nodes: Float,
    avg_connections: Float,
  )
}
```

### 函数

#### `default_config() -> NeatConfig`
返回默认 NEAT 配置。

#### `xor_config() -> NeatConfig`
返回针对 XOR 问题优化的配置。

#### `viva_soul_config() -> NeatConfig`
返回用于 VIVA 灵魂网络（PAD -> 行为）的配置。

#### `create_population(config: NeatConfig, seed: Int) -> Population`
创建具有最小网络的初始种群。

**参数：**
- `config`：NEAT 配置
- `seed`：用于可复现性的随机种子

**返回：**包含 `config.population_size` 个基因组的种群。

#### `forward(genome: Genome, inputs: List(Float)) -> List(Float)`
通过基因组的神经网络执行前向传播。

**参数：**
- `genome`：要评估的网络
- `inputs`：输入值（长度必须匹配 `num_inputs`）

**返回：**输出激活值（长度等于 `num_outputs`）

#### `mutate_weights(genome: Genome, config: NeatConfig, seed: Int) -> Genome`
对连接权重进行变异。

**参数：**
- `genome`：要变异的基因组
- `config`：包含变异率的配置
- `seed`：随机种子

**返回：**具有变异权重的新基因组。

#### `mutate_add_node(genome: Genome, population: Population, seed: Int) -> #(Genome, Population)`
通过拆分现有连接添加新的隐藏节点。

**参数：**
- `genome`：要变异的基因组
- `population`：种群（用于创新跟踪）
- `seed`：随机种子

**返回：**元组（变异后的基因组，更新后的种群）。

#### `mutate_add_connection(genome: Genome, population: Population, seed: Int) -> #(Genome, Population)`
在未连接的节点之间添加新连接。

**参数：**
- `genome`：要变异的基因组
- `population`：种群（用于创新跟踪）
- `seed`：随机种子

**返回：**元组（变异后的基因组，更新后的种群）。

#### `crossover(parent1: Genome, parent2: Genome, seed: Int) -> Genome`
使用 NEAT 交叉从两个父代创建后代。

**注意：**`parent1` 应具有更高或相等的适应度。

**参数：**
- `parent1`：适应度较高的父代
- `parent2`：适应度较低的父代
- `seed`：随机种子

**返回：**子代基因组。

#### `compatibility_distance(genome1: Genome, genome2: Genome, config: NeatConfig) -> Float`
计算两个基因组之间的遗传距离。

**参数：**
- `genome1`、`genome2`：要比较的基因组
- `config`：超额、不相连和权重项的系数

**返回：**距离值（越低 = 越相似）。

#### `speciate(population: Population, config: NeatConfig) -> Population`
根据兼容性将基因组划分为物种。

**参数：**
- `population`：要进行物种划分的种群
- `config`：兼容性阈值

**返回：**更新了物种分配的种群。

#### `evolve(population: Population, fitness_results: List(FitnessResult), config: NeatConfig, seed: Int) -> Population`
将种群进化到下一代。

**参数：**
- `population`：当前种群
- `fitness_results`：每个基因组的适应度
- `config`：NEAT 配置
- `seed`：随机种子

**返回：**下一代种群。

#### `get_best(population: Population) -> Option(Genome)`
返回适应度最高的基因组。

#### `get_stats(population: Population) -> PopulationStats`
返回种群统计信息。

#### `genome_to_string(genome: Genome) -> String`
基因组的调试字符串表示。

---

## viva/neural/holomap

### 类型

#### `Elite`
```gleam
pub type Elite {
  Elite(
    genome_id: Int,
    behavior: Behavior,
    hrr_vector: List(Float),
    fitness: Float,
    generation_added: Int,
  )
}
```

#### `MapElitesGrid`
```gleam
pub type MapElitesGrid {
  MapElitesGrid(
    cells: Dict(#(Int, Int), Elite),
    grid_size: Int,
    behavior_dims: Int,
    min_bounds: List(Float),
    max_bounds: List(Float),
  )
}
```

#### `HoloMapConfig`
```gleam
pub type HoloMapConfig {
  HoloMapConfig(
    grid_size: Int,
    behavior_dims: Int,
    hrr_dim: Int,
    initial_novelty_weight: Float,
    final_novelty_weight: Float,
    decay_midpoint: Int,
    batch_size: Int,
    tournament_size: Int,
  )
}
```

#### `HoloMapStats`
```gleam
pub type HoloMapStats {
  HoloMapStats(
    generation: Int,
    best_fitness: Float,
    coverage: Float,
    qd_score: Float,
    novelty_weight: Float,
  )
}
```

### 函数

#### `default_config() -> HoloMapConfig`
返回默认 HoloMAP 配置（20x20 网格）。

#### `fast_config() -> HoloMapConfig`
返回快速配置（10x10 网格）。

#### `qwen3_optimized_config() -> HoloMapConfig`
返回 Qwen3 推荐的配置（5x5 网格，逐步扩展）。

#### `new_grid(config: HoloMapConfig) -> MapElitesGrid`
创建空的 MAP-Elites 档案。

#### `behavior_to_cell(behavior: Behavior, grid: MapElitesGrid) -> #(Int, Int)`
将行为描述符映射到网格单元坐标。

#### `try_add_elite(grid: MapElitesGrid, genome_id: Int, behavior: Behavior, hrr_vector: List(Float), fitness: Float, generation: Int) -> #(MapElitesGrid, Bool)`
尝试向网格添加精英（单元级精英保留）。

**返回：**元组（更新后的网格，是否已添加）。

#### `get_elites(grid: MapElitesGrid) -> List(Elite)`
返回档案中的所有精英。

#### `coverage(grid: MapElitesGrid) -> Float`
返回已占用单元的百分比（0-100）。

#### `qd_score(grid: MapElitesGrid) -> Float`
返回所有精英的适应度之和。

#### `adaptive_novelty_weight(generation: Int, config: HoloMapConfig) -> Float`
使用 Sigmoid 衰减计算新颖性权重。

#### `tournament_select(grid: MapElitesGrid, tournament_size: Int, seed: Int) -> Option(Elite)`
通过锦标赛选择机制选出精英。

#### `hrr_to_behavior(hrr_vector: List(Float), dims: Int) -> Behavior`
从 HRR 向量中提取行为描述符。

#### `hrr_to_2d_behavior(hrr_vector: List(Float)) -> Behavior`
提取 2D 行为（前 2 个 HRR 维度）。

#### `normalize_hrr(vector: List(Float)) -> List(Float)`
对 HRR 向量进行 L2 归一化。

#### `normalize_grid_hrr(grid: MapElitesGrid) -> MapElitesGrid`
对网格中的所有 HRR 向量进行归一化（每 10 代调用一次）。

#### `holographic_crossover(parent1: Elite, parent2: Elite, blend_ratio: Float) -> List(Float)`
按给定比例混合两个 HRR 向量。

#### `compute_stats(grid: MapElitesGrid, generation: Int, config: HoloMapConfig) -> HoloMapStats`
计算档案统计信息。

---

## viva/neural/glands

### 类型

#### `GlandsConfig`
```gleam
pub type GlandsConfig {
  GlandsConfig(
    llm_dim: Int,
    hrr_dim: Int,
    seed: Int,
    gpu_layers: Int,
  )
}
```

#### `GlandsHandle`
```gleam
pub opaque type GlandsHandle {
  GlandsHandle(resource: Dynamic)
}
```

#### `DistillationResult`
```gleam
pub type DistillationResult {
  DistillationResult(
    text: String,
    embedding: List(Float),
    hrr_vector: List(Float),
    dimensions: Int,
  )
}
```

### 函数

#### `default_config() -> GlandsConfig`
返回默认配置（4096 LLM 维，8192 HRR 维）。

#### `qwen_config() -> GlandsConfig`
返回 Qwen 2.5 14B 的配置（5120 维）。

#### `small_config() -> GlandsConfig`
返回小型模型的配置（2048 维）。

#### `neat_config() -> GlandsConfig`
返回 NEAT 网络的配置（64 维）。

#### `init(config: GlandsConfig) -> Result(GlandsHandle, String)`
初始化 Glands 系统（创建 GPU 上下文）。

**返回：**用于后续操作的句柄或错误消息。

#### `project(handle: GlandsHandle, embedding: List(Float)) -> Result(List(Float), String)`
将嵌入投影到 HRR 空间。

**参数：**
- `handle`：Glands 句柄
- `embedding`：输入向量（长度必须匹配 `llm_dim`）

**返回：**HRR 向量（长度等于 `hrr_dim`）。

#### `bind(handle: GlandsHandle, a: List(Float), b: List(Float)) -> Result(List(Float), String)`
通过循环卷积绑定两个 HRR 向量（GPU 加速）。

**参数：**
- `handle`：Glands 句柄
- `a`、`b`：HRR 向量（长度必须为 `hrr_dim`）

**返回：**绑定后的向量。

#### `unbind(handle: GlandsHandle, trace: List(Float), key: List(Float)) -> Result(List(Float), String)`
通过循环相关从全息轨迹中解绑定（检索）。

**参数：**
- `handle`：Glands 句柄
- `trace`：全息轨迹
- `key`：用于解绑定的键

**返回：**检索到的向量（近似值）。

#### `similarity(a: List(Float), b: List(Float)) -> Result(Float, String)`
计算余弦相似度（SIMD 加速）。

**返回：**[-1, 1] 范围内的值。

#### `batch_similarity(vectors: List(List(Float)), query: List(Float)) -> Result(List(Float), String)`
计算多个向量与查询向量的相似度（并行）。

#### `superpose(vectors: List(List(Float))) -> Result(List(Float), String)`
叠加多个向量（相加并归一化）。

#### `check() -> String`
返回系统状态字符串。

**示例：**`"GLANDS_ULTRA_OK (SIMD: AVX2, GPU: CUDA, Threads: 16)"`

#### `benchmark(handle: GlandsHandle, iterations: Int) -> String`
运行基准测试并返回计时报告。

---

## 旧版领域模块已移除

先前迭代中的领域专用训练模块已从当前代码库中移除。

---

## viva/lifecycle/jolt

CPU 上的刚体仿真。需要可选的 `viva_jolt` NIF；`native/viva_jolt/README.md` 说明了如何构建它。

`World` 是可变的：函数会就地修改它，而不会返回一个新的 `World`。接受 `BodyId` 的函数在世界中不存在该物体时返回 `False` 或 `Error(Nil)`。

### 类型

#### `World`
Jolt 物理世界的不透明类型。

#### `Vec3`
```gleam
pub type Vec3 {
  Vec3(x: Float, y: Float, z: Float)
}
```

#### `Quat`
```gleam
pub type Quat {
  Quat(x: Float, y: Float, z: Float, w: Float)
}
```

#### `MotionType`
```gleam
pub type MotionType {
  Static
  Kinematic
  Dynamic
}
```

`Static` 物体从不移动，`Kinematic` 物体仅通过代码移动且忽略力，`Dynamic` 物体则由完整仿真驱动。

#### `BodyId`
```gleam
pub type BodyId {
  BodyId(index: Int)
}
```

#### `BodyState`
```gleam
pub type BodyState {
  BodyState(
    id: BodyId,
    position: Vec3,
    velocity: Vec3,
    angular_velocity: Vec3,
    rotation: Quat,
    active: Bool,
  )
}
```

#### `RayHit`
```gleam
pub type RayHit {
  RayHit(body: BodyId, fraction: Float, point: Vec3)
}
```

#### `RayResult`
```gleam
pub type RayResult {
  Hit(RayHit)
  Miss
}
```

#### `ContactEventType`
```gleam
pub type ContactEventType {
  ContactAdded
  ContactPersisted
  ContactRemoved
}
```

#### `ContactEvent`
```gleam
pub type ContactEvent {
  ContactEvent(
    event_type: ContactEventType,
    body1: BodyId,
    body2: BodyId,
    normal: Vec3,
    penetration_depth: Float,
    contact_point: Vec3,
  )
}
```

`normal` 是将 `body2` 推出碰撞的方向。`contact_point` 是 Jolt 接触流形的基准偏移，不是任一表面上的精确点。在 `ContactRemoved` 事件中，`normal`、`penetration_depth` 和 `contact_point` 均为零。

### 向量与四元数

#### `vec3(x: Float, y: Float, z: Float) -> Vec3`
创建向量。

#### `vec3_zero() -> Vec3`
返回零向量。

#### `vec3_up()`, `vec3_down()`, `vec3_forward()`, `vec3_back()`, `vec3_right()`, `vec3_left()`
返回单位向量 +Y、-Y、+Z、-Z、+X 和 -X。每个函数都不接受参数，并返回一个 `Vec3`。

#### `quat(x: Float, y: Float, z: Float, w: Float) -> Quat`
创建四元数。

#### `quat_identity() -> Quat`
返回单位四元数（无旋转）。

### 世界

#### `world_new() -> World`
创建一个空世界，采用 Jolt 默认重力，即沿 -Y 方向的 9.81 m/s²。

#### `step(world: World, dt: Float) -> Int`
将仿真推进 `dt` 秒，并返回已执行的总步数。

#### `step_n(world: World, n: Int, dt: Float) -> Int`
将仿真推进 `n` 步，每步 `dt` 秒，并返回已执行的总步数。

#### `optimize(world: World) -> Nil`
优化宽相位。添加静态物体后调用。

#### `body_count(world: World) -> Int`
返回物体数量。

#### `get_tick(world: World) -> Int`
返回已执行的总步数。

#### `check() -> String`
返回 NIF 的版本字符串。

### 物体创建

新物体的密度为 1000 kg/m³、摩擦系数为 0.5、恢复系数为 0.5；质量由形状决定。如果 Jolt 拒绝形状（例如半径为负的球体），则不会添加物体，返回的 `BodyId` 不匹配任何物体。

#### `create_box(world: World, position: Vec3, half_extents: Vec3, motion_type: MotionType) -> BodyId`
添加长方体。`half_extents` 是其在每个轴向上尺寸的一半。

#### `create_sphere(world: World, position: Vec3, radius: Float, motion_type: MotionType) -> BodyId`
添加球体。

#### `create_capsule(world: World, position: Vec3, half_height: Float, radius: Float, motion_type: MotionType) -> BodyId`
添加胶囊体。`half_height` 是其圆柱部分高度的一半，不含端盖。

#### `create_cylinder(world: World, position: Vec3, half_height: Float, radius: Float, motion_type: MotionType) -> BodyId`
添加圆柱体。

### 物体状态

#### `get_state(world: World, body: BodyId) -> Result(BodyState, Nil)`
在一个值中获取位置、速度、旋转和活动状态。

#### `get_position(world: World, body: BodyId) -> Result(Vec3, Nil)`
获取位置。

#### `set_position(world: World, body: BodyId, position: Vec3) -> Bool`
将物体瞬移。

#### `get_rotation(world: World, body: BodyId) -> Result(Quat, Nil)`
获取旋转。

#### `set_rotation(world: World, body: BodyId, rotation: Quat) -> Bool`
设置旋转。

#### `get_velocity(world: World, body: BodyId) -> Result(Vec3, Nil)`
获取线速度。

#### `set_velocity(world: World, body: BodyId, velocity: Vec3) -> Bool`
设置线速度。

#### `get_angular_velocity(world: World, body: BodyId) -> Result(Vec3, Nil)`
获取角速度。

#### `set_angular_velocity(world: World, body: BodyId, velocity: Vec3) -> Bool`
设置角速度。

#### `is_active(world: World, body: BodyId) -> Bool`
返回物体是否处于唤醒状态。Jolt 会让静止的物体进入睡眠。

#### `activate(world: World, body: BodyId) -> Bool`
唤醒物体。

#### `deactivate(world: World, body: BodyId) -> Bool`
使物体进入睡眠。

### 力与移动

#### `add_force(world: World, body: BodyId, force: Vec3) -> Bool`
为下一步添加力，单位为 N。

#### `add_torque(world: World, body: BodyId, torque: Vec3) -> Bool`
为下一步添加扭矩，单位为 N·m。

#### `add_impulse(world: World, body: BodyId, impulse: Vec3) -> Bool`
施加冲量，单位为 N·s。

#### `add_angular_impulse(world: World, body: BodyId, impulse: Vec3) -> Bool`
施加角冲量，单位为 N·m·s。

#### `move_kinematic(world: World, body: BodyId, target_position: Vec3, target_rotation: Quat, dt: Float) -> Bool`
赋予物体在 `dt` 秒内到达目标所需的速度。移动发生在下一次 `step` 中。

#### `move_kinematic_to(world: World, body: BodyId, target: Vec3, dt: Float) -> Bool`
与 `move_kinematic` 相同，但目标旋转为单位四元数，因此已旋转的物体会转回该方向。

### 物体属性

#### `get_friction(world: World, body: BodyId) -> Result(Float, Nil)`
获取摩擦系数。

#### `set_friction(world: World, body: BodyId, friction: Float) -> Bool`
设置摩擦系数。

#### `get_restitution(world: World, body: BodyId) -> Result(Float, Nil)`
获取恢复系数（弹性）。

#### `set_restitution(world: World, body: BodyId, restitution: Float) -> Bool`
设置恢复系数，从 0（无弹跳）到 1。

#### `get_gravity_factor(world: World, body: BodyId) -> Result(Float, Nil)`
获取物体的重力倍率。

#### `set_gravity_factor(world: World, body: BodyId, factor: Float) -> Bool`
设置重力倍率：0 表示失重，1 表示正常。

### 查询

#### `cast_ray(world: World, origin: Vec3, direction: Vec3) -> RayResult`
查找射线上的第一个物体。`direction` 的长度就是射线长度，`fraction` 表示命中点沿射线的位置，范围为 0 到 1。从物体内部出发的射线会在 0 处命中该物体。

#### `cast_ray_down(world: World, from: Vec3, distance: Float) -> RayResult`
沿 -Y 方向投射射线，用于地面检测。

#### `has_contacts(world: World) -> Bool`
返回是否有未读的接触事件。

#### `get_contacts(world: World) -> List(ContactEvent)`
返回自上次调用以来的接触事件并清除它们。未读事件会累积，因此请定期调用。

---

## 错误处理模式

### Result 类型

大多数函数返回 `Result(T, String)` 进行错误处理：

```gleam
case glands.init(glands.default_config()) {
  Ok(handle) -> {
    // Use handle
    case glands.bind(handle, vec_a, vec_b) {
      Ok(result) -> result
      Error(msg) -> {
        io.println("Bind failed: " <> msg)
        fallback_bind(vec_a, vec_b)
      }
    }
  }
  Error(msg) -> {
    io.println("Init failed: " <> msg)
    panic as "GPU initialization required"
  }
}
```

### 查询

Jolt 物体查询返回 `Result(T, Nil)`。唯一的失败情况是世界中不存在该 `BodyId`，因此没有错误消息：

```gleam
import gleam/float
import gleam/io
import viva/lifecycle/jolt

pub fn print_height(world: jolt.World, body: jolt.BodyId) -> Nil {
  case jolt.get_position(world, body) {
    Ok(position) -> io.println("Height: " <> float.to_string(position.y))
    Error(Nil) -> io.println("No such body")
  }
}
```

`neat.get_best` 和 `holomap.tournament_select` 则返回 `Option`。
