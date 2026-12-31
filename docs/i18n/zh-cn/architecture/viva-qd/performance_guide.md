# VIVA-QD 性能指南

## 概述

本指南介绍如何通过优化策略让 VIVA-QD 达到最大吞吐量。目标性能：在 RTX 4090 上达到每秒 320,000+ 次评估。

## 硬件要求

### 最低配置
- CPU：8 核，16 线程
- GPU：NVIDIA RTX 3070（8GB 显存）
- 内存：32GB
- 存储：SSD（用于 BEAM 冷启动）

### 推荐配置
- CPU：Intel i9-13900K / AMD Ryzen 9 7950X（24+ 核）
- GPU：NVIDIA RTX 4090（24GB 显存）
- 内存：64GB DDR5
- 存储：NVMe SSD

### 最佳配置
- 与推荐配置相同
- 多块 GPU（多 GPU 支持正在开发中）
- 128GB 内存，用于超大规模种群

## 软件配置

### CUDA 设置

```bash
# Verify CUDA installation
nvidia-smi
nvcc --version

# Set CUDA paths
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export PATH=$CUDA_HOME/bin:$PATH
```

### Erlang VM 调优

创建 `vm.args` 文件：

```
## Enable dirty schedulers
+SDcpu 16
+SDio 8

## Increase process limit
+P 1000000

## Enable HiPE (if available)
# +native

## Memory allocator tuning
+MBas aobf
+MBlmbcs 512

## Scheduler binding
+sbt db

## Enable busy waiting (reduces latency, increases CPU)
+sbwt short
```

### Rust 编译

在 `native/viva_glands/Cargo.toml` 中：

```toml
[profile.release]
opt-level = 3
lto = "fat"
codegen-units = 1
strip = true
debug = false

[profile.release.build-override]
opt-level = 3
```

不要在 NIF 中加入 `panic = "abort"`：否则 Rust 一旦 panic，整个 Erlang 虚拟机都会停止，而不是返回一个错误。

构建命令：

```bash
RUSTFLAGS="-C target-cpu=native -C target-feature=+avx2,+fma" \
  cargo build --release
```

## 批大小优化

### 寻找最佳批大小

```gleam
/// Run batch size sweep to find optimal configuration
pub fn batch_size_sweep(config: QDConfig) {
  let batch_sizes = [100, 250, 500, 1000, 2000, 4000, 4800, 6000, 8000]

  list.each(batch_sizes, fn(batch_size) {
    let start = erlang.system_time(microsecond)

    // Run 10 batches
    range_inclusive(1, 10)
    |> list.each(fn(_) {
      batch_evaluate(generate_random_weights(batch_size, 867), config)
    })

    let elapsed = erlang.system_time(microsecond) - start
    let evals_per_sec = batch_size * 10 * 1_000_000 / elapsed

    io.println(
      "Batch " <> int.to_string(batch_size)
      <> ": " <> int.to_string(evals_per_sec) <> " evals/sec"
    )
  })
}
```

### 各 GPU 的典型结果

| GPU | 最佳批大小 | 峰值评估/秒 | 显存占用 |
|-----|---------------|----------------|------------|
| RTX 3070 | 2,000 | 145,000 | 6.5GB |
| RTX 3080 | 3,200 | 210,000 | 8.2GB |
| RTX 3090 | 4,000 | 265,000 | 14.1GB |
| RTX 4090 | 4,800 | 320,000 | 12.4GB |

### 内存与吞吐量的权衡

```
VRAM Usage = base + (batch_size * per_genome)

where:
  base = ~430MB (CUDA context, cuFFT plans, projection matrix)
  per_genome = ~2.5KB (weights + activations + intermediates)
```

对于 24GB 显存：
```
max_batch = (24000 - 430) / 0.0025 = ~9.4M
practical_max = ~8000 (leaving headroom for cuFFT)
```

## 降低数据传输开销

### 问题：Erlang-Rust 边界

每次 NIF 调用都会产生：
- List -> Vec 转换（每 1000 个浮点数约 2us）
- Vec -> List 转换（每 1000 个浮点数约 3us）

### 方案 1：批量 API

不要这样写：
```gleam
// BAD: 1000 NIF calls
list.map(genomes, fn(g) {
  glands.project(handle, g.weights)
})
```

改为：
```gleam
// GOOD: 1 NIF call
glands.batch_project(handle, list.map(genomes, fn(g) { g.weights }))
```

### 方案 2：资源句柄

跨调用保持 GPU 资源存活：

```gleam
// Initialize once
let handle = glands.init(config)

// Reuse handle for all operations
list.each(generations, fn(_) {
  let results = glands.batch_forward(handle, weights, inputs)
  // ...
})
```

### 方案 3：脏调度器

NIF 函数使用脏调度器，避免阻塞 BEAM：

```rust
#[rustler::nif(schedule = "DirtyCpu")]
fn glands_bind(...) -> ...
```

这样，GPU 操作执行期间 Erlang 进程可以继续运行。

## 并行化策略

### 级别 1：Erlang 进程并行

```gleam
/// Evaluate genomes in parallel using OTP
pub fn parallel_evaluate(genomes: List(Genome), workers: Int) {
  let chunks = list.sized_chunk(genomes, list.length(genomes) / workers)

  // Spawn workers
  let tasks = list.map(chunks, fn(chunk) {
    task.async(fn() {
      list.map(chunk, evaluate_genome)
    })
  })

  // Collect results
  list.flat_map(tasks, task.await_forever)
}
```

### 级别 2：Rust Rayon 并行

```rust
// Parallel batch evaluation in Rust
pub fn batch_evaluate(weights: &[Vec<f32>], inputs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    weights.par_iter()
        .zip(inputs.par_iter())
        .map(|(w, i)| forward_single(w, i))
        .collect()
}
```

### 级别 3：GPU 并行

```rust
// Batched forward pass on GPU
fn batch_forward_gpu(
    weights_batch: &Tensor,  // [batch, weight_count]
    inputs_batch: &Tensor,   // [batch, input_dim]
) -> Tensor {
    // All batches processed in single CUDA kernel
    let layer1 = inputs_batch.matmul(&weights_batch.slice(...));
    let activated = layer1.relu();
    // ...
}
```

### 级别 4：CUDA 流（高级）

```rust
// Overlap H2D, compute, D2H across multiple streams
fn pipelined_evaluation(batches: &[Batch]) {
    let streams: Vec<CUstream> = (0..3).map(|_| cuda::stream_create()).collect();

    for (i, batch) in batches.iter().enumerate() {
        let stream = &streams[i % 3];

        // Previous batch's D2H overlaps with current batch's compute
        cuda::memcpy_htod_async(batch.d_input, batch.h_input, stream);
        cuda::kernel_launch_async(forward_kernel, batch, stream);
        cuda::memcpy_dtoh_async(batch.h_output, batch.d_output, stream);
    }

    cuda::device_synchronize();
}
```

## 内存优化

### 降低 HRR 内存占用

如果 HRR 维度过大：

```gleam
// Use smaller HRR for initial exploration
let fast_config = HoloMapConfig(
  ..default_config(),
  hrr_dim: 4096,  // Instead of 8192
)

// Switch to full resolution for final training
let final_config = HoloMapConfig(
  ..default_config(),
  hrr_dim: 8192,
)
```

### 基因组压缩

对于大型种群，压缩非活跃基因组：

```gleam
/// Compress genome by removing disabled connections
pub fn compress_genome(genome: Genome) -> CompressedGenome {
  let active_connections = list.filter(genome.connections, fn(c) { c.enabled })
  CompressedGenome(
    id: genome.id,
    node_count: list.length(genome.nodes),
    connections: active_connections,
    fitness: genome.fitness,
  )
}
```

### 档案剪枝

对于超长时间运行，剪除低质量精英：

```gleam
/// Remove bottom 10% of elites when archive is full
pub fn prune_archive(grid: MapElitesGrid, threshold: Float) -> MapElitesGrid {
  let elites = get_elites(grid)
  let sorted = list.sort(elites, fn(a, b) { float.compare(a.fitness, b.fitness) })
  let cutoff = float.truncate(int.to_float(list.length(sorted)) *. threshold)
  let to_remove = list.take(sorted, cutoff)

  list.fold(to_remove, grid, fn(g, elite) {
    let cell = behavior_to_cell(elite.behavior, g)
    MapElitesGrid(..g, cells: dict.delete(g.cells, cell))
  })
}
```

## 性能分析

### Erlang 性能分析

```erlang
% In Erlang shell
fprof:trace(start).
% Run training
viva_trainer:train(50, Config).
fprof:trace(stop).
fprof:profile().
fprof:analyse([{dest, "profile.txt"}]).
```

### Rust 性能分析

```bash
# CPU profiling with perf
perf record -g ./target/release/benchmark
perf report

# CUDA profiling with nsys
nsys profile --stats=true ./target/release/benchmark
nsys-ui profile.qdrep
```

### GPU 利用率监控

```bash
# Real-time GPU monitoring
watch -n 0.5 nvidia-smi

# Detailed metrics
nvidia-smi dmon -s pucvmet -d 1

# With nvtop (recommended)
nvtop
```

## 常见性能问题

### 问题 1：GPU 利用率低

**症状：**GPU 利用率 < 50%，但吞吐量进入平台期

**原因：**
- 批大小过小
- 数据准备中的 CPU 瓶颈
- 过多同步

**解决方案：**
1. 增大批大小
2. 使用异步数据传输
3. 将 CPU 和 GPU 工作流水线化

### 问题 2：内存抖动

**症状：**性能随时间下降，交换空间使用量高

**原因：**
- 种群过大，超出内存容量
- NIF 内存泄漏
- Erlang 项构建效率低下

**解决方案：**
1. 减少种群规模
2. 检查 Rust 内存泄漏
3. 使用资源句柄而非大型项

### 问题 3：BEAM 调度器阻塞

**症状：**其他 Erlang 进程失去响应

**原因：**
- NIF 在普通调度器上运行
- 长时间规约且不让出执行权

**解决方案：**
1. NIF 使用 `schedule = "DirtyCpu"`
2. 将工作拆成更小的块
3. 使用带回调的异步 NIF

### 问题 4：热降频

**症状：**持续负载后性能下降

**原因：**
- GPU 过热
- CPU 温度限制

**解决方案：**
1. 改善机箱气流
2. 略微减小批大小
3. 在各代之间增加散热暂停

## 基准测试

### 标准基准测试套件

```gleam
pub fn run_benchmarks() {
  io.println("=== VIVA-QD Benchmark Suite ===")
  io.println("")

  // 1. Raw NIF throughput
  benchmark_nif_throughput()

  // 2. Forward pass throughput
  benchmark_forward_pass()

  // 3. Full evaluation throughput
  benchmark_full_evaluation()

  // 4. QD algorithm overhead
  benchmark_qd_overhead()
}

fn benchmark_nif_throughput() {
  let handle = glands.init(glands.default_config())
  let vec_a = list.repeat(0.5, 8192)
  let vec_b = list.repeat(0.3, 8192)

  let start = erlang.system_time(microsecond)
  range_inclusive(1, 10000)
  |> list.each(fn(_) { glands.bind(handle, vec_a, vec_b) })
  let elapsed = erlang.system_time(microsecond) - start

  io.println("NIF bind: " <> int.to_string(10000 * 1_000_000 / elapsed) <> " ops/sec")
}
```

### 预期结果（RTX 4090）

```
=== VIVA-QD Benchmark Suite ===

NIF bind: 245,000 ops/sec
NIF similarity: 12,500,000 ops/sec
Forward pass (batch 4800): 880,000 forwards/sec
Full evaluation: 320,000 evals/sec
QD overhead: 2.3% of total time
Archive update: 0.12us per elite
Speciation: 45us per generation

Total training throughput: 314,000 genome-generations/sec
```

## 调优检查清单

生产运行前：

- [ ] 将 CUDA 驱动程序更新到最新版本
- [ ] 使用 `--release` 和原生 CPU 标志编译 Rust
- [ ] 启用 Erlang VM 脏调度器
- [ ] 针对 GPU 优化批大小
- [ ] 监控内存使用量
- [ ] 验证散热余量
- [ ] 配置检查点保存
- [ ] 合理设置日志级别（不使用 DEBUG）
- [ ] 提高进程限制（`+P` 标志）

## 快速参考

### 各领域的性能目标

| 领域 | 批大小 | 目标评估/秒 | 说明 |
|--------|------------|------------------|-------|
| XOR | 1000 | 1,500,000 | 简单任务，CPU 可能更快 |
| MuJoCo | 2000 | 150,000 | 复杂物理仿真 |
| Atari | 500 | 45,000 | 帧渲染 |

### GPU 显存预算

| 组件 | 大小 |
|-----------|------|
| CUDA 上下文 | 300MB |
| cuFFT 计划 | 50MB |
| 投影矩阵 | 128MB |
| HRR 缓冲区（3x） | 192KB |
| 批次权重 | 2.5KB/genome |
| 批次激活值 | 1KB/genome |
| **开销** | **~480MB** |
| **每批** | **~3.5KB/genome** |
