# 计算后端

VIVA 用 Gleam 编写，在 CPU 上运行。Nx/EXLA 是加速神经模块的可选方式，仓库中没有任何东西依赖它。

有三条规则处处适用：

1. **Pure 后端受到支持。**它是参考结果，而不是临时的替代品。
2. **加速是可选的。**没有加速，VIVA 也必须能构建、运行并通过测试。
3. **后端可以共享逻辑，但不能因此删除任何一个。**共享代码没问题；为了共享而去掉 `Pure`、`Nx` 或 `CUDA` 则不行。

## 三个选项

它们定义在 `viva/neural/nx_backend` 中：

| 后端 | 运行位置 | 状态 |
|:--|:--|:--|
| `Pure` | CPU，通过 `viva_tensor` | 已实现并经过测试 |
| `Nx` | 提供者选择的设备 | 桥接已实现，提供者不包含在内 |
| `CUDA(gpu_index)` | 与 `Nx` 相同的路径 | 与 `Nx` 相同。索引尚未使用 |

`Pure` 的意思是不使用 Nx。`viva_tensor` 有自己的原生库，用于大型运算，同样是可选的。

## 谁在使用

| 使用后端 | 不使用后端 |
|:--|:--|
| `viva/neural/network_accelerated` | 灵魂、记忆和身体 |
| `viva/neural/conv` | 监督者和遥测 |
| | `experiments/` 中的实验 |

因此，目前 GPU 不会让灵魂运行得更快。

## 选择后端

```gleam
import gleam/io
import gleam/string
import viva/neural/nx_backend.{Nx, Pure}
import viva_tensor/tensor

pub fn main() {
  let assert Ok(a) = tensor.matrix(2, 2, [1.0, 2.0, 3.0, 4.0])

  // 始终在 CPU 上。
  io.println(string.inspect(nx_backend.matmul(a, a, Pure)))

  // 已加载提供者时用 Nx，否则用 CPU。
  io.println(string.inspect(nx_backend.matmul(a, a, Nx)))

  // `Nx` 此刻实际代表什么。
  io.println(string.inspect(nx_backend.effective_backend(Nx)))
}
```

没有提供者时，两个乘积相等，最后一行是 `Pure`。

`network_accelerated.forward` 会自行选择：已加载 Nx 就用 Nx，否则用 Pure。`network_accelerated.forward_with_backend` 和 `conv.forward_with_backend` 则以参数形式接收后端。

## 没有提供者时

这是正常情况。`nx_backend` 的每个函数仍会返回结果：

| 调用 | 结果 |
|:--|:--|
| 使用 `Nx` 或 `CUDA(_)` 的任何运算 | 与 `Pure` 相同 |
| `init()`、`cuda_available()` | `False` |
| `default_device()` | `"cpu"` |
| `set_backend("cuda")` | 在日志中写入警告，并继续使用 CPU |
| `jit(f)`、`jit2(f)` | 原样返回 `f` |
| `to_gpu(t)` | 张量留在内存中 |

`test/nx_backend_fallback_test.gleam` 对三个后端都做了检查。

## 提供 Nx

VIVA 没有 Elixir 代码，因此提供者必须来自使用 VIVA 的应用。它是一个名为 `VivaNx` 的 Elixir 模块，与 Nx 一起放在代码路径中。让它在 GPU 上运行的是 EXLA。

- 它必须导出 `src/ffi/viva_nx_check.erl` 中 `contract/0` 列出的每个函数。只要缺少一个，整个提供者就会被拒绝，VIVA 继续使用 CPU。
- 检查只运行一次，结果会被缓存。如果之后才加载提供者，请调用 `nx_backend.init()`。

测试会加载一个假的提供者，以证明桥接确实会调用它。**本仓库没有测试过任何真实的 Nx/EXLA 提供者**，因此没有可引用的速度数据，还有两点尚未确定：

- 使用提供者时，结果的最后几位可能与 `Pure` 不同。
- 形状不匹配时，`Pure` 返回 `Error`。使用提供者时，行为取决于提供者。

## 在后端之间共享逻辑

公共逻辑可以放在一处，只要每个后端仍能独立工作。

| 适合共享 | 留在各后端中 |
|:--|:--|
| 类型，例如 `Backend`、`Activation` 和 `Tensor` | 算术运算本身 |
| 对形状、轴、填充和步长的检查 | 在 CPU 与设备之间移动数据 |
| 批次的拆分与合并 | 编译（`jit`） |
| 后端的选择：`effective_backend` | |
| 测试用例和预期结果 | |

添加或修改运算时：

1. 先写 `Pure` 版本。它定义了正确答案。
2. 在 `effective_backend` 之后添加 `Nx | CUDA(_)` 分支。
3. 如果它调用了提供者的新函数，也要把该函数加入 `contract/0`。
4. 在 `test/nx_backend_fallback_test.gleam` 中测试三个后端。

核心不参与其中：`viva/soul`、`viva/memory` 和 `viva/embodied/embodiment` 不得导入后端。浏览器运行的是同一份代码。

## `viva/infra/gpu` 只是桩代码

它有自己的 `CPU`、`GPU` 和 `ExlaCpu` 类型，用于批量处理心情。它的原生部分 `viva_gpu_ffi.erl` 不做任何计算：

- `gpu.detect()` 总是返回 `CPU`，这条路径可以正常工作。
- 手动传入 `GPU` 或 `ExlaCpu` 会得到错误的结果：心情批次原样返回，矩阵函数返回空列表。

请始终传入 `gpu.detect()` 的返回值。

## 其他原生代码

这些库不是 Nx 后端。每个都是可选的，并有自己的 API。

| 库 | 用途 | 需要 | 缺少时 |
|:--|:--|:--|:--|
| `native/c` | 为 `viva/memory/simd` 提供快速向量运算 | AVX2 和 FMA | 使用 Erlang 实现的相同函数 |
| `native/viva_burn` | 批量网络和一个 2D 物理任务 | 默认 CUDA，另有 `cpu` 特性 | 调用以 `undef` 崩溃 |
| `native/viva_glands` | 全息向量 | 默认 CUDA；用 `make glands-cpu` 构建 CPU 版 | 调用以 `undef` 崩溃 |
| `native/viva_jolt` | 3D 物理 | 仅需 CPU | 调用以 `undef` 崩溃 |
| `native/viva_llm` | 语言模型的隐藏状态 | 一个 GGUF 模型 | 调用以 `undef` 崩溃 |

需要 `viva_burn`、`viva_jolt` 或 `viva_llm` 的测试会在库缺失时自动跳过。`site/kernel` 用 Rust 写成，是公开网站所用的灵魂算术，编译为 WebAssembly。`native/viva_inheritance` 把同一份源代码编译成一个实验用的程序：先运行 `make native-inheritance`，再用 `gleam run -- inheritance --engine=native` 启动它。它不是 NIF，BEAM 是默认引擎和参照，缺少该程序会报错。
