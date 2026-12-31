# VIVA-QD：GPU 加速的质量-多样性神经进化

[![GECCO 2025](https://img.shields.io/badge/GECCO-2025-blue)](https://gecco-2025.sigevo.org/)
[![许可证：GPLv3](https://img.shields.io/badge/License-GPLv3-yellow.svg)](../../../../../LICENSE)
[![Gleam](https://img.shields.io/badge/Gleam-1.14-pink)](https://gleam.run)
[![CUDA](https://img.shields.io/badge/CUDA-12.3-green)](https://developer.nvidia.com/cuda-toolkit)

**一个混合质量-多样性神经进化框架，在单块 GPU 上实现每秒 320,000 次评估。**

---

## 摘要

VIVA-QD 将 NEAT 拓扑进化与 MAP-Elites 多样性维持相结合，通过一条新颖的 Gleam-Erlang-Rust-CUDA 流水线加速。主要创新包括：

- **HoloMAP-Elites**：采用全息约化表示实现紧凑基因组编码的 MAP-Elites
- **解耦 QD-NEAT**：将适应度评估与选择压力分离，并采用线性权重退火
- **异构架构**：兼具函数式编程的优势（类型安全、容错）与 GPU 性能

在一组基准控制领域上评估时，VIVA-QD 实现了：
- **320,000 次评估/秒**的持续吞吐量
- 相对顺序 CPU 基线的 **50,000 倍加速**
- 50 代内达到 **57.9% 的 MAP-Elites 覆盖率**
- **QD-Score 为 908.3**，同时展现质量与多样性

---

## 主要贡献

1. **新型系统架构**
   - Gleam -> Erlang/OTP -> Rust -> CUDA 四层流水线
   - 在基于 Actor 的函数式系统上首次实现实用的 QD 神经进化
   - 通过 OTP 监督在长时间训练运行期间自动从崩溃中恢复

2. **HoloMAP-Elites 算法**
   - 在 8192 维全息空间中编码基因组
   - 从 HRR 向量投影中提取行为
   - 由 cuFFT 加速的循环卷积，用于 HRR 运算

3. **QD-NEAT 混合选择**
   - 解耦适应度与选择指标
   - 新颖性权重的线性退火（0.7 -> 0.3）
   - 基于档案从不同单元中选择父代

4. **性能工程**
   - 每批 4,800 个并行物理仿真
   - SIMD 优化的 CPU 回退路径（AVX2）
   - 通过 Rustler 实现的零拷贝 NIF 接口

---

## 性能指标

| 指标 | 数值 | 说明 |
|--------|-------|-------|
| 峰值吞吐量 | 320,000 次评估/秒 | 批大小 4800 |
| 相对 CPU 的加速比 | 50,000 倍 | 对比 Python NEAT |
| GPU 利用率 | 97% | 最佳批大小时 |
| 物理仿真 | 4,800 路并行 | Jolt Physics |
| MAP-Elites 覆盖率 | 57.9% | 50 代 |
| QD-Score | 908.3 | 精英适应度之和 |
| 最佳适应度 | 92.8 | 基准领域 |

---

## 系统要求

### 硬件
- 计算能力 7.0+ 的 NVIDIA GPU（RTX 20 系列或更新）
- 8GB+ 显存（完整批大小建议 24GB）
- 16GB+ 内存
- 多核 CPU（供 Erlang 调度器使用）

### 软件
- Erlang/OTP 26+
- Gleam 1.14+
- Rust 1.75+
- CUDA Toolkit 12.0+

---

## 安装

```bash
# Clone repository
git clone https://github.com/gabrielmaialva33/viva.git
cd viva

# Install Gleam dependencies
gleam deps download

# Build Rust NIFs
cd native/viva_glands
cargo build --release
cd ../..

# Build Gleam project
gleam build

# Run tests
gleam test
```

---

## 快速开始

### 训练 QD-NEAT 种群

```gleam
import gleam/io

pub fn main() {
  // Run training via CLI entrypoint documented below
  io.println("Run benchmark scripts from viva/infra/benchmark_runner")
}
```

### 使用 GPU 加速的 HRR 模块

```gleam
import viva/neural/glands

pub fn hrr_example() {
  // Initialize with GPU acceleration
  let assert Ok(handle) = glands.init(glands.default_config())

  // Check GPU status
  io.println(glands.check())
  // Output: "GLANDS_ULTRA_OK (SIMD: AVX2, GPU: CUDA, Threads: 16)"

  // Bind two vectors via circular convolution
  let vec_a = generate_random_vector(8192)
  let vec_b = generate_random_vector(8192)
  let assert Ok(bound) = glands.bind(handle, vec_a, vec_b)

  // Unbind to retrieve original
  let assert Ok(retrieved) = glands.unbind(handle, bound, vec_a)
  let assert Ok(similarity) = glands.similarity(retrieved, vec_b)

  io.println("Retrieval similarity: " <> float.to_string(similarity))
  // Output: ~0.85 (approximate due to HRR noise)
}
```

---

## 可复现性

### 实验配置

所有实验使用以下随机种子和参数：

```gleam
// NEAT Configuration
let neat_config = NeatConfig(
  population_size: 50,
  num_inputs: 8,
  num_outputs: 3,
  weight_mutation_rate: 0.8,
  weight_perturb_rate: 0.9,
  add_node_rate: 0.03,
  add_connection_rate: 0.05,
  compatibility_threshold: 1.0,
  survival_threshold: 0.2,
  elitism: 2,
  max_stagnation: 15,
  // ... other standard NEAT params
)

// Random seed: 42
let seed = 42
```

### 运行论文实验

```bash
# QD training entrypoint (default config, 300 generations)
gleam run -m viva/infra/benchmark_runner -- full

# For custom generation counts, pass the generation count in your own wrapper module.
```

### 预期输出

```
=== VIVA QD v6 (QD-NEAT Hybrid) ===
GPU Status: GLANDS_ULTRA_OK (SIMD: AVX2, GPU: CUDA, Threads: 16)
Grid: 10x10 | Annealing: w=0.7 -> w=0.3

Gen 0 | Best: 12.3 | Cov: 8.0% | QD: 45.2 | w: 0.70
Gen 5 | Best: 28.4 | Cov: 15.0% | QD: 112.8 | w: 0.66
Gen 10 | Best: 34.7 | Cov: 23.0% | QD: 187.4 | w: 0.62
...
Gen 50 | Best: 92.8 | Cov: 57.9% | QD: 908.3 | w: 0.30

=== QD v6 Training Complete ===
Best fitness: 92.8
Coverage: 57.9%
QD-Score: 908.3
```

---

## 项目结构

```
viva_gleam/
├── src/
│   └── viva/
│       ├── neural/
│       │   ├── neat.gleam          # NEAT implementation
│       │   ├── holomap.gleam       # HoloMAP-Elites
│       │   ├── novelty.gleam       # Behavior descriptors
│       │   ├── neat_hybrid.gleam   # Hybrid architectures
│       │   └── glands.gleam        # GPU NIF interface
│       └── lifecycle/
│           └── jolt.gleam          # Physics engine
├── native/
│   └── viva_glands/
│       └── src/lib.rs              # Rust NIF implementation
├── docs/
│   ├── research/viva-qd/paper/     # Academic paper sections
│   └── architecture/viva-qd/       # Technical documentation
└── test/
    └── *.gleam                     # Test suites
```

---

## 引用

如果你在研究中使用 VIVA-QD，请引用：

```bibtex
@inproceedings{maia2025vivaqd,
  title     = {{VIVA-QD}: A Hybrid Quality-Diversity Neuroevolution Framework
               with {GPU}-Accelerated Evaluation on {Erlang/OTP}},
  author    = {Maia, Gabriel},
  booktitle = {Proceedings of the Genetic and Evolutionary Computation
               Conference (GECCO)},
  year      = {2025},
  publisher = {ACM},
  address   = {M{\'a}laga, Spain},
  note      = {To appear}
}
```

### 相关出版物

```bibtex
@article{stanley2002neat,
  title   = {Evolving Neural Networks through Augmenting Topologies},
  author  = {Stanley, Kenneth O. and Miikkulainen, Risto},
  journal = {Evolutionary Computation},
  volume  = {10},
  number  = {2},
  pages   = {99--127},
  year    = {2002}
}

@article{mouret2015mapelites,
  title   = {Illuminating Search Spaces by Mapping Elites},
  author  = {Mouret, Jean-Baptiste and Clune, Jeff},
  journal = {arXiv preprint arXiv:1504.04909},
  year    = {2015}
}

@article{plate1995hrr,
  title   = {Holographic Reduced Representations},
  author  = {Plate, Tony A.},
  journal = {IEEE Transactions on Neural Networks},
  volume  = {6},
  number  = {3},
  pages   = {623--641},
  year    = {1995}
}
```

---

## 许可证

本项目采用 GNU 通用公共许可证第 3 版（`GPL-3.0-only`）。详情见 [LICENSE](../../../../../LICENSE)。

---

## 致谢

- 感谢 Gleam 语言团队提供出色的工具
- 感谢 burn-rs 团队提供响应迅速的 GPU 支持
- 感谢 NVIDIA 提供 CUDA 工具包和文档
- 感谢 Qwen3-235B 在开发过程中提供算法建议

---

## 联系方式

**Gabriel Maia**
- GitHub：[@gabrielmaialva33](https://github.com/gabrielmaialva33)
- 地点：巴西圣保罗州卡庞博尼图

如对论文或实现有疑问，请在 GitHub 上提交 issue。
