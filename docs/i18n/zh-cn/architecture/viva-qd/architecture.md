# VIVA-QD 技术架构

## 概述

VIVA-QD 实现了一个跨四个技术层的异构神经进化系统：Gleam（应用）、Erlang/OTP（监督）、Rust（原生桥接）和 CUDA（计算）。

## 系统图

```
+============================================================================+
||                              VIVA-QD ARCHITECTURE                          |
+============================================================================+

    +------------------------------------------------------------------+
    |                         GLEAM APPLICATION                         |
    |------------------------------------------------------------------|
    | viva/neural/neat.gleam     | NEAT genome, mutations, crossover   |
    | viva/neural/holomap.gleam  | MAP-Elites grid, behavior mapping   |
    | viva/neural/novelty.gleam  | Behavior descriptors, novelty calc  |
    | [legacy] domain-specific trainers removed    | Domain-specific trainers removed          |
    +------------------------------------------------------------------+
                                    |
                                    | Gleam FFI (@external)
                                    v
    +------------------------------------------------------------------+
    |                        ERLANG/OTP RUNTIME                         |
    |------------------------------------------------------------------|
    | viva/supervisor.gleam      | OTP supervisor tree                  |
    | gleam_otp                  | Process management, gen_server       |
    | BEAM VM                    | Scheduler, garbage collection        |
    +------------------------------------------------------------------+
                                    |
                                    | Rustler NIF
                                    v
    +------------------------------------------------------------------+
    |                         RUST NATIVE LAYER                         |
    |------------------------------------------------------------------|
    | native/viva_glands/        | HRR operations, projections          |
    |   - glands_init()          | Initialize GPU context               |
    |   - glands_bind()          | Circular convolution (cuFFT)         |
    |   - glands_project()       | LLM -> HRR projection (Candle)       |
    |   - glands_similarity()    | SIMD cosine similarity               |
    +------------------------------------------------------------------+
                                    |
                                    | CUDA Driver API
                                    v
    +------------------------------------------------------------------+
    |                          CUDA COMPUTE                             |
    |------------------------------------------------------------------|
    | cuFFT                      | FFT for circular convolution         |
    | Candle CUDA                | Tensor operations, matmul            |
    | burn-rs                    | Batched neural network forward       |
    | Custom Kernels             | Complex multiplication                |
    +------------------------------------------------------------------+
```

## 组件详情

### 1. Gleam 应用层

#### 1.1 NEAT 实现（`viva/neural/neat.gleam`）

核心类型：

```gleam
/// Node in the neural network
pub type NodeGene {
  NodeGene(id: Int, node_type: NodeType, activation: ActivationType)
}

/// Connection between nodes
pub type ConnectionGene {
  ConnectionGene(
    in_node: Int,
    out_node: Int,
    weight: Float,
    enabled: Bool,
    innovation: Int,  // Historical marking
  )
}

/// Complete genome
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

/// Population with speciation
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

关键函数：

| 函数 | 用途 |
|----------|---------|
| `create_population(config, seed)` | 初始化最小网络 |
| `forward(genome, inputs)` | 拓扑前向传播 |
| `mutate_weights(genome, config, seed)` | 扰动/重置权重 |
| `mutate_add_node(genome, pop, seed)` | 拆分连接 |
| `mutate_add_connection(genome, pop, seed)` | 添加新突触 |
| `crossover(parent1, parent2, seed)` | 按创新编号对齐 |
| `speciate(population, config)` | 对相似基因组分组 |
| `evolve(population, results, config, seed)` | 完整的代际步骤 |

#### 1.2 HoloMAP-Elites（`viva/neural/holomap.gleam`）

核心类型：

```gleam
/// Elite stored in archive cell
pub type Elite {
  Elite(
    genome_id: Int,
    behavior: Behavior,
    hrr_vector: List(Float),
    fitness: Float,
    generation_added: Int,
  )
}

/// MAP-Elites archive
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

关键函数：

| 函数 | 用途 |
|----------|---------|
| `new_grid(config)` | 创建空档案 |
| `behavior_to_cell(behavior, grid)` | 将行为映射到网格单元 |
| `try_add_elite(grid, ...)` | 单元级精英保留更新 |
| `get_elites(grid)` | 检索所有精英 |
| `coverage(grid)` | 已填充百分比 |
| `qd_score(grid)` | 精英适应度之和 |
| `adaptive_novelty_weight(gen, config)` | Sigmoid 衰减 |
| `tournament_select(grid, size, seed)` | 从档案中选择 |

#### 1.3 领域训练器（旧版）

旧版训练器模块已从本代码库中移除。剩余的训练器行为现在通过核心神经进化模块（`neat`、`holomap`、`novelty`）和 NIF 支持的物理仿真来运行。

当前仓库没有专用的旧版领域模块。

### 2. Erlang/OTP 层

#### 2.1 监督树

```
viva_supervisor (one_for_one)
    |
    +-- soul_pool_supervisor (simple_one_for_one)
    |       |
    |       +-- soul_worker_1
    |       +-- soul_worker_2
    |       +-- ...
    |
    +-- glands_supervisor (one_for_one)
    |       |
    |       +-- glands_manager (GPU resource)
    |
    +-- telemetry_supervisor (rest_for_one)
            |
            +-- metrics_collector
            +-- metrics_reporter
```

#### 2.2 进程通信

```
                    +-----------------+
                    |   Trainer       |
                    | (orchestrator)  |
                    +-----------------+
                           |
        +------------------+------------------+
        |                  |                  |
        v                  v                  v
+---------------+  +---------------+  +---------------+
| Worker 1      |  | Worker 2      |  | Worker N      |
| (genome eval) |  | (genome eval) |  | (genome eval) |
+---------------+  +---------------+  +---------------+
        |                  |                  |
        +------------------+------------------+
                           |
                           v
                  +------------------+
                  | Glands Manager   |
                  | (GPU resource)   |
                  +------------------+
```

### 3. Rust 原生层

#### 3.1 NIF 接口（`native/viva_glands/src/lib.rs`）

```rust
// Resource handle wrapping GPU state
struct GlandsResource {
    llm: Option<Arc<Mutex<LlmResource>>>,
    projection_gpu: Option<Mutex<ProjectionGPU>>,
    projection_cpu: QuantizedProjection,
    hrr_gpu: Option<Mutex<HrrWorkspaceGPU>>,
    hrr_cpu: Mutex<HrrWorkspace>,
    config: GlandsConfig,
    has_gpu: bool,
}

// NIF functions
#[rustler::nif]
fn glands_init(config: NifConfig) -> Result<ResourceArc<GlandsResource>, String>

#[rustler::nif(schedule = "DirtyCpu")]
fn glands_project(resource, embedding) -> Result<Vec<f32>, String>

#[rustler::nif(schedule = "DirtyCpu")]
fn glands_bind(resource, a, b) -> Result<Vec<f32>, String>

#[rustler::nif(schedule = "DirtyCpu")]
fn glands_unbind(resource, trace, key) -> Result<Vec<f32>, String>

#[rustler::nif]
fn glands_similarity(a, b) -> Result<f32, String>

#[rustler::nif]
fn glands_batch_similarity(vectors, query) -> Result<Vec<f32>, String>

#[rustler::nif]
fn glands_superpose(vectors) -> Result<Vec<f32>, String>

#[rustler::nif]
fn glands_check() -> String

#[rustler::nif]
fn glands_benchmark(resource, iterations) -> String
```

#### 3.2 CPU 回退（SIMD）

```rust
/// SIMD-accelerated cosine similarity (AVX2)
#[inline(always)]
fn cosine_similarity_simd(a: &[f32], b: &[f32]) -> f32 {
    let dot = dot_product_simd(a, b);
    let norm_a = norm_simd(a);
    let norm_b = norm_simd(b);

    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    dot / (norm_a * norm_b)
}

/// AVX2-friendly dot product
#[inline(always)]
fn dot_product_simd(a: &[f32], b: &[f32]) -> f32 {
    // Process 8 floats at a time
    let chunks = a.len() / 8;
    let mut sum = 0.0f32;

    for i in 0..chunks {
        let offset = i * 8;
        // Unrolled for compiler auto-vectorization
        sum += a[offset+0] * b[offset+0]
             + a[offset+1] * b[offset+1]
             + a[offset+2] * b[offset+2]
             + a[offset+3] * b[offset+3]
             + a[offset+4] * b[offset+4]
             + a[offset+5] * b[offset+5]
             + a[offset+6] * b[offset+6]
             + a[offset+7] * b[offset+7];
    }
    // Handle remainder...
    sum
}
```

### 4. CUDA 计算层

#### 4.1 cuFFT HRR 运算

```rust
struct HrrWorkspaceGPU {
    dim: usize,
    plan: cufft_sys::cufftHandle,
    d_a: CUdeviceptr,       // Device buffer A
    d_b: CUdeviceptr,       // Device buffer B
    d_result: CUdeviceptr,  // Result buffer
    kernel_func: CUfunction,
    _module: CUmodule,
}

impl HrrWorkspaceGPU {
    fn bind(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>, String> {
        // 1. H2D copy (interleaved complex)
        cuda::memcpy_htod_sync(self.d_a, &to_complex(a))?;
        cuda::memcpy_htod_sync(self.d_b, &to_complex(b))?;

        // 2. Forward FFT
        cufft::exec_c2c(self.plan, self.d_a, self.d_a, FORWARD)?;
        cufft::exec_c2c(self.plan, self.d_b, self.d_b, FORWARD)?;

        // 3. Complex multiply (custom kernel)
        self.complex_mul_kernel(false)?;

        // 4. Inverse FFT
        cufft::exec_c2c(self.plan, self.d_result, self.d_result, INVERSE)?;

        // 5. D2H copy and extract real
        cuda::memcpy_dtoh_sync(&mut result, self.d_result)?;
        Ok(extract_real_normalized(&result, self.dim))
    }
}
```

#### 4.2 自定义 CUDA 内核

```cuda
extern "C" __global__ void complex_mul(
    const float2* __restrict__ a,
    const float2* __restrict__ b,
    float2* __restrict__ out,
    int n,
    int conjugate_b
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float ar = a[idx].x;
        float ai = a[idx].y;
        float br = b[idx].x;
        float bi = conjugate_b ? -b[idx].y : b[idx].y;
        // Complex multiplication
        out[idx].x = ar * br - ai * bi;
        out[idx].y = ar * bi + ai * br;
    }
}
```

#### 4.3 Candle 投影

```rust
struct ProjectionGPU {
    weights: Tensor,        // [hrr_dim, llm_dim] on GPU
    device: Device,
    llm_dim: usize,
    hrr_dim: usize,
}

impl ProjectionGPU {
    fn project(&self, embedding: &[f32]) -> Result<Vec<f32>, String> {
        // Create input tensor [1, llm_dim]
        let input = Tensor::from_vec(embedding.to_vec(), (1, self.llm_dim), &self.device)?;

        // Matrix multiply: [1, llm_dim] x [llm_dim, hrr_dim]^T = [1, hrr_dim]
        let result = input.matmul(&self.weights.t()?)?;

        // L2 normalize
        let norm = result.sqr()?.sum_all()?.sqrt()?;
        let normalized = result.broadcast_div(&norm)?;

        normalized.flatten_all()?.to_vec1::<f32>()
    }
}
```

## 数据流

### 前向传播数据流

```
Gleam                    Erlang                   Rust                     CUDA
  |                        |                        |                        |
  | genome                 |                        |                        |
  +----------------------->|                        |                        |
  |                        | NIF call               |                        |
  |                        +----------------------->|                        |
  |                        |                        | weights[]              |
  |                        |                        +----------------------->|
  |                        |                        |                        |
  |                        |                        |      GPU forward       |
  |                        |                        |<-----------------------+
  |                        |                        |                        |
  |                        | outputs[]              |                        |
  |                        |<-----------------------+                        |
  |  outputs[]             |                        |                        |
  |<-----------------------+                        |                        |
  |                        |                        |                        |
```

### 内存布局

```
BEAM Heap              Rust Stack/Heap           GPU Memory
+-------------+        +---------------+         +------------------+
| Genome      |        | Vec<f32>      |         | d_weights        |
| (Gleam)     |  --->  | weights       |  --->   | (cuBLAS format)  |
+-------------+        +---------------+         +------------------+
                              |
                       Zero-copy when possible
                       (resource_arc pattern)
```

## 性能特征

### 延迟分解

这些数字是估计值。仓库中没有对应的基准测试日志。

| 操作 | 时间（us） | 说明 |
|-----------|-----------|-------|
| Gleam -> Erlang FFI | 0.1 | 可忽略 |
| Erlang -> Rust NIF | 2.0 | 列表转换 |
| Rust -> CUDA H2D | 15.0 | 8192 个浮点数 |
| cuFFT forward | 8.0 | 8192 点 C2C |
| Complex multiply | 1.2 | 自定义内核 |
| cuFFT inverse | 8.0 | 8192 点 C2C |
| CUDA -> Rust D2H | 12.0 | 8192 个浮点数 |
| Rust -> Erlang | 3.0 | Vec -> List |
| **HRR 绑定总计** | **~50** | 单次操作 |

### 吞吐量优化

1. **批处理**：将传输开销分摊到多个操作上
2. **异步流**：重叠执行 H2D、计算和 D2H
3. **资源池化**：跨 NIF 调用复用 GPU 句柄
4. **脏调度器**：防止阻塞 BEAM 调度器

### 内存使用

| 组件 | 大小 | 说明 |
|-----------|------|-------|
| HRR 缓冲区（每个句柄） | 3 x 8192 x 8 bytes = 192KB | 复数浮点数 |
| 投影矩阵 | 4096 x 8192 x 4 bytes = 128MB | FP32 |
| cuFFT 计划 | ~1MB | 已缓存 |
| CUDA 上下文 | ~300MB | 每进程 |
| **每个 Glands 总计** | **~430MB** | GPU 显存 |

## 错误处理

### Gleam 层

```gleam
case glands.bind(handle, a, b) {
  Ok(result) -> process_result(result)
  Error(msg) -> {
    telemetry.log_error("glands_bind_failed", msg)
    fallback_cpu_bind(a, b)
  }
}
```

### Rust 层

```rust
fn glands_bind(...) -> Result<Vec<f32>, String> {
    // Dimension validation
    if a.len() != resource.config.hrr_dim {
        return Err(format!("Dimension mismatch: expected {}, got {}",
            resource.config.hrr_dim, a.len()));
    }

    // GPU with CPU fallback
    if let Some(ref gpu) = resource.hrr_gpu {
        match gpu.lock() {
            Ok(g) => g.bind(&a, &b),
            Err(_) => {
                // GPU lock failed, use CPU
                resource.hrr_cpu.lock()?.bind(&a, &b)
            }
        }
    } else {
        resource.hrr_cpu.lock()?.bind(&a, &b)
    }
}
```

### OTP 监督

```
Supervisor Strategy: one_for_one

Child crash -> Restart child only
Max restarts: 10 per 60 seconds
On max exceeded: Escalate to parent supervisor
```

## 配置参考

### GlandsConfig

```gleam
pub type GlandsConfig {
  GlandsConfig(
    llm_dim: Int,     // Input embedding dimension (4096)
    hrr_dim: Int,     // HRR vector dimension (8192)
    seed: Int,        // Projection matrix seed (42)
    gpu_layers: Int,  // GPU layers for LLM (99 = all)
  )
}
```

### NeatConfig

```gleam
pub type NeatConfig {
  NeatConfig(
    population_size: Int,           // 50-200
    num_inputs: Int,                // Domain-specific
    num_outputs: Int,               // Domain-specific
    weight_mutation_rate: Float,    // 0.8
    weight_perturb_rate: Float,     // 0.9
    add_node_rate: Float,           // 0.03
    add_connection_rate: Float,     // 0.05
    disable_rate: Float,            // 0.01
    compatibility_threshold: Float, // 1.0-3.0
    excess_coefficient: Float,      // 1.0
    disjoint_coefficient: Float,    // 1.0
    weight_coefficient: Float,      // 0.4
    survival_threshold: Float,      // 0.2
    elitism: Int,                   // 2
    max_stagnation: Int,            // 15
  )
}
```

### HoloMapConfig

```gleam
pub type HoloMapConfig {
  HoloMapConfig(
    grid_size: Int,               // 5-20
    behavior_dims: Int,           // 2
    hrr_dim: Int,                 // 4096-8192
    initial_novelty_weight: Float, // 0.7
    final_novelty_weight: Float,  // 0.2-0.3
    decay_midpoint: Int,          // 15-20
    batch_size: Int,              // 30-50
    tournament_size: Int,         // 3-4
  )
}
```

## VIVA 仿真可视化器（旧版，已移除）

本节记录的是一个用于已移除仿真客户端的旧版 Bevy 可视化器（`bevy_simulator`）。当前仓库不再包含此客户端代码。

### 1. WebSocket 消息协议

通信使用 JSON 序列化消息。MessagePack 是计划中的优化，用于降低网络开销。

#### **发往客户端（Gleam -> Bevy）**

这些消息是从 Gleam 服务器发送到 Bevy 客户端的命令或状态更新。

```json
// Example Clientbound Message Enum (conceptual)
[
  // Sets the entire state of the table. Used for initial setup and state correction.
  {
    "type": "SetTableState",
    "balls": [
      { "id": 0, "position": [0.0, 0.2, 0.5], "velocity": [0.0, 0.0, 0.0], "is_active": true },
      { "id": 1, "position": [-0.1, 0.2, -0.5], "velocity": [0.0, 0.0, 0.0], "is_active": true }
    ]
  },
  // Commands the client to allow the user to place the cue ball.
  // The provided region is a constraint for legal placement.
  {
    "type": "PlaceCueBall",
    "region": { "type": "kitchen", "extents": [2.0, 1.0] }
  },
  // Informs the client that the game has ended and who won.
  {
    "type": "GameEnd",
    "winner": "PlayerA"
  }
]
```

#### **发往服务器（Bevy -> Gleam）**

这些消息是从 Bevy 客户端发送到 Gleam 服务器的事件或结果。

```json
// Example Serverbound Message Enum (conceptual)
[
  // Sent by Bevy upon successful connection and initialization.
  {
    "type": "Ready"
  },
  // Sent when the player executes a shot.
  {
    "type": "ShotTaken",
    "cue_ball_id": 0,
    "force": 50.0, // A value representing shot power
    "angle_xy": 1.57, // Horizontal angle in radians
    "angle_z": 0.1, // Vertical angle for elevation
    "spin": {
      "top": 0.2, // -1.0 to 1.0
      "side": -0.5 // -1.0 to 1.0 (english)
    }
  },
  // Sent after a physics simulation has concluded (all balls stopped).
  {
    "type": "ShotResult",
    "balls": [
      { "id": 0, "position": [0.5, 0.2, 1.0], "is_active": false }, // Ball 0 was pocketed
      { "id": 1, "position": [-0.3, 0.2, -0.8], "is_active": true }
    ]
  },
  // Sent after the user places the cue ball during a ball-in-hand scenario.
  {
    "type": "CueBallPlaced",
    "position": [-0.4, 0.2, 0.6]
  }
]
```

### 2. Bevy 项目结构

该项目遵循标准 Bevy 应用程序布局。

**`Cargo.toml` 依赖：**

```toml
[dependencies]
bevy = "0.13"
bevy_xpbd_3d = "0.4"
tokio = { version = "1", features = ["full"] }
tokio-tungstenite = "0.23"
futures-util = "0.3"
serde = { version = "1.0", features = ["derive"] }
serde_json = "1.0"
```

**目录结构：**

```
bevy_simulator/
├── Cargo.toml
└── src/
    ├── main.rs         # App entry point, Bevy plugins
    ├── components.rs   # Custom components (e.g., Ball, Cue)
    ├── resources.rs    # Global resources (e.g., WebSocket connection)
    ├── systems/        # Game logic systems
    │   ├── setup.rs
    │   ├── network.rs
    │   ├── physics.rs
    │   └── rendering.rs
    └── plugins/        # Custom Bevy plugins for organization
```

### 3. 球体渲染细节

在 RTX 4090 等高端硬件上，结合程序化纹理和先进 PBR 材质来实现照片级逼真的台球。

**程序化球体纹理：**

系统启动时会生成球体纹理。完整的字体渲染器很复杂；一种更简单的方法是将预渲染的数字精灵绘制到彩色圆形背景上。

```rust
// In a Bevy system, e.g., setup_ball_materials
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

fn generate_ball_texture(
    color: Color,
    number: u8,
    number_sprite: &Image, // Pre-loaded sprite asset
    images: &mut ResMut<Assets<Image>>,
) -> Handle<Image> {
    let size = Extent3d { width: 512, height: 512, depth_or_array_layers: 1 };
    let mut image = Image::new_fill(
        size,
        TextureDimension::D2,
        &color.as_rgba_u8(),
        TextureFormat::Rgba8UnormSrgb,
        default(),
    );

    // This is a simplified concept. A real implementation would need
    // to correctly blend the number_sprite onto the background.
    // E.g., copy pixels from the sprite to the center of the `image` buffer.

    images.add(image)
}
```

**PBR 材质设置：**

`StandardMaterial` 的清漆属性是仿真球体逼真效果的关键，这些属性模拟基材上的抛光反射涂层。

```rust
// In a Bevy system, when spawning a ball entity
commands.spawn((
    PbrBundle {
        mesh: meshes.add(Sphere::new(0.057)), // Standard pool ball diameter
        material: materials.add(StandardMaterial {
            base_color_texture: Some(ball_texture_handle), // From procedural generation
            // Simulates the polished plastic/resin of the ball
            metallic: 0.1,
            perceptual_roughness: 0.08,
            // The crucial clear coat layer
            clearcoat: 1.0, // Full strength clearcoat
            clearcoat_perceptual_roughness: 0.01, // Very smooth coat
            ..default()
        }),
        ..default()
    },
    // ... other components like RigidBody, Collider, etc.
));
```

**环境与阴影：**

- **反射：**加载 HDRI 环境贴图并设置为 `EnvironmentMapLight`，在球体上实现逼真的基于图像的反射。
- **阴影：**在主要 `DirectionalLight` 上启用高质量阴影，让物体具有落地感。

### 4. bevy_xpbd 中的旋转物理

`bevy_xpbd` 支持直接施加角向力来模拟旋转。

**施加旋转：**

击球时，`ShotTaken` 参数会转换为施加到母球 `RigidBody` 上的物理力和扭矩。

```rust
use bevy::prelude::*;
use bevy_xpbd_3d::prelude::*;

fn apply_shot_physics(
    // Query for the cue ball entity
    mut query: Query<(&mut LinearVelocity, &mut AngularVelocity, &Transform), With<CueBall>>,
    shot_params: Res<ShotParams>, // Resource holding shot data
) {
    for (mut lin_vel, mut ang_vel, transform) in query.iter_mut() {
        // 1. Apply linear force for the main shot power
        let forward_vector = transform.forward();
        *lin_vel = LinearVelocity(forward_vector * shot_params.power);

        // 2. Apply torque for spin (english, top/back spin)
        let transform = transform.compute_transform();
        let right_vector = transform.right();
        let up_vector = transform.up();

        // Top/back spin applies torque around the right-axis
        let topspin_torque = right_vector * shot_params.spin.top * 100.0;
        // Side spin applies torque around the up-axis
        let sidespin_torque = up_vector * shot_params.spin.side * 100.0;

        *ang_vel = AngularVelocity(topspin_torque + sidespin_torque);
    }
}
```

**高级效果：**

- **马格努斯效应：**通常没有内置。可以实现为自定义系统，向球体施加 `ExternalForce`。力按 `F = k * cross(angular_velocity, linear_velocity)` 计算，使球体轨迹弯曲。
- **摩擦与阻尼：**为所有球体添加 `LinearDamping(0.5)` 和 `AngularDamping(0.8)` 组件，以模拟台呢造成的旋转和速度衰减。这些值需要仔细调优。

### 5. 状态同步边界情况

Bevy 中的状态机根据服务器消息管理游戏流程。

- **初始球桌设置：**
  1. Bevy 连接 WebSocket 并发送 `Serverbound::Ready`。
  2. Bevy 进入 `WaitingForState` 状态。
  3. Gleam 发送 `Clientbound::SetTableState`。
  4. Bevy 移除所有现有球体，并根据接收到的位置生成新球体，同时应用 `RigidBody` 和 `Collider` 组件。

- **自由球（母球放置）：**
  1. Gleam 发送 `Clientbound::PlaceCueBall`。
  2. Bevy 进入 `PlacingCueBall` 状态。母球的 `RigidBody` 被设置为 `Kinematic`，其 `Collider` 被暂时禁用或移到非碰撞层。
  3. 一个系统更新母球的 `Transform`，使其跟随鼠标光标，并受服务器发送的区域约束。
  4. 玩家点击时，Bevy 发送带有最终位置的 `Serverbound::CueBallPlaced`。
  5. Bevy 等待 Gleam 发来新的 `Clientbound::SetTableState`，以确认放置并将母球恢复为 `Dynamic` `RigidBody`。

- **犯规处理：**
  - Bevy 的职责仅限于报告仿真结果。
  - 击球后，Bevy 发送 `Serverbound::ShotResult`。
  - Gleam 的逻辑判断是否犯规（例如母球入袋、未触碰库边）。
  - 如果犯规，Gleam 的响应将先发送 `SetTableState`（必要时重新生成球体），随后为对手发送 `PlaceCueBall` 消息。

- **游戏结束条件：**
  - Gleam 跟踪游戏规则。满足获胜条件时（例如合法击入 8 号球），它会发送 `Clientbound::GameEnd`。
  - Bevy 接收此消息，进入 `GameOver` 状态，并可显示包含结果的 UI 元素。

### 6. 性能指标系统

调试覆盖层提供实时性能反馈，这对优化至关重要。

```rust
use bevy::diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin};
use bevy::prelude::*;

// Component to tag the FPS text UI element
#[derive(Component)]
struct FpsText;

// System to set up the UI
fn setup_performance_ui(mut commands: Commands) {
    commands.spawn((
        TextBundle::from_sections([
            TextSection::new(
                "FPS: ",
                TextStyle { font_size: 20.0, color: Color::WHITE, ..default() },
            ),
            TextSection::from_style(TextStyle { font_size: 20.0, color: Color::GOLD, ..default() }),
            // Add more sections for other metrics
        ]).with_style(Style {
            position_type: PositionType::Absolute,
            top: Val::Px(5.0),
            left: Val::Px(5.0),
            ..default()
        }),
        FpsText,
    ));
}

// System to update the UI
fn update_fps_text(
    diagnostics: Res<DiagnosticsStore>,
    mut query: Query<&mut Text, With<FpsText>>,
) {
    for mut text in &mut query {
        if let Some(fps) = diagnostics.get(&FrameTimeDiagnosticsPlugin::FPS) {
            if let Some(value) = fps.smoothed() {
                // Update the value of the second section
                text.sections[1].value = format!("{value:.2}");
            }
        }
        // Update other metrics like network latency from a resource
    }
}

// In the main App builder:
// app.add_plugins(FrameTimeDiagnosticsPlugin)
//    .add_systems(Startup, setup_performance_ui)
//    .add_systems(Update, update_fps_text);
```
- **物理步数：**可通过在固定更新物理调度中递增资源计数器来跟踪。
- **网络延迟：**可通过记录与服务器之间的 ping-pong 消息时间来测量。
- **内存使用量：**更复杂；需要平台特定的库或外部工具。
