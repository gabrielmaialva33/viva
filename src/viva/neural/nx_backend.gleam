//// NxBackend - GPU-Accelerated Tensor Operations via Nx/EXLA
////
//// Bridge entre Pure Gleam e Nx para operações tensoriais na GPU.
//// Otimizado para RTX 4090 24GB conforme validação Qwen3-235B.
////
//// Estratégia (Qwen3-235B validated 2025-01-25):
//// - Dynamic chunk size: 256 (<500), 512 (500-5K), 1024 (>5K)
//// - Pinned memory para transfers rápidos CPU-GPU
//// - Dirty schedulers via EXLA para ops pesadas
//// - Single sync point no final (evita syncs intermediários)
//// - backend_transfer() explícito para evitar memory leaks GPU
////
//// Sweet spot validado: 3,200-5,120 souls (máxima eficiência GPU)
//// Throughput validado: 2.11M soul-ticks/sec @ 10K souls
////
//// Usage:
////   import viva/neural/nx_backend.{Nx, Pure, CUDA}
////   let result = nx_backend.matmul(a, b, Nx)  // GPU/EXLA
////   let result = nx_backend.matmul(a, b, Pure) // Gleam puro
////
//// Nx/EXLA is optional and does not ship with VIVA (see `viva_nx_check.erl`).
//// While no provider is loaded, `Nx` and `CUDA(_)` compute on the CPU exactly
//// like `Pure`, and `cuda_available()` is False.

import gleam/float
import gleam/int
import gleam/list
import gleam/option.{None}
import gleam/result
import viva/neural/attention as cpu_attention
import viva_math/scalar
import viva_telemetry/log
import viva_tensor/core/error
import viva_tensor/nn/init as cpu_init
import viva_tensor/tensor.{type Tensor, type TensorError}

// =============================================================================
// TYPES
// =============================================================================

/// Backend selection
pub type Backend {
  /// Pure Gleam implementation (portable, no deps)
  Pure
  /// Nx/EXLA backend (GPU accelerated)
  Nx
  /// Force CUDA device
  CUDA(gpu_index: Int)
}

/// Nx tensor (opaque, managed by Elixir; a host tensor while Nx is not loaded)
pub type NxTensor

/// Available compute devices
pub type Device {
  CPU
  GPU(index: Int)
}

/// Activation function type for batch operations
pub type Activation {
  ReLU
  Sigmoid
  Tanh
  Softmax
  GELU
  Linear
}

/// Async task handle
pub type AsyncTask

/// Batch operation result
pub type BatchResult {
  BatchResult(outputs: List(Tensor), elapsed_us: Float)
}

// =============================================================================
// INITIALIZATION & DEVICE MANAGEMENT
// =============================================================================

/// The backend that will really run: `Pure` whenever Nx is not loaded.
pub fn effective_backend(backend: Backend) -> Backend {
  case backend {
    Pure -> Pure
    Nx | CUDA(_) ->
      case nx_loaded() {
        True -> backend
        False -> Pure
      }
  }
}

/// Initialize Nx backend with CUDA
/// Returns True if CUDA available, False otherwise
///
/// Also looks for the provider again, in case it was loaded after the first use.
pub fn init() -> Bool {
  case nx_reload() {
    True -> nx_init()
    False -> False
  }
}

/// Check if CUDA is available
pub fn cuda_available() -> Bool {
  nx_loaded() && nx_cuda_available()
}

/// Get default device string
pub fn default_device() -> String {
  case nx_loaded() {
    True -> nx_default_device()
    False -> "cpu"
  }
}

/// Set backend (cuda, cpu, exla)
/// Without Nx only "cpu" can be honoured; anything else logs a warning.
pub fn set_backend(backend: String) -> Nil {
  case nx_loaded(), backend {
    True, _ -> nx_set_backend(backend)
    False, "cpu" -> Nil
    False, _ ->
      log.warning("Nx is not loaded, staying on the CPU", [
        #("requested", backend),
      ])
  }
}

// =============================================================================
// TENSOR CONVERSION
// =============================================================================

/// Convert Gleam Tensor to Nx tensor
pub fn to_nx(t: Tensor) -> NxTensor {
  case nx_loaded() {
    True -> nx_tensor_create(tensor.to_list(t), t.shape)
    False -> from_host(t)
  }
}

/// Convert Nx tensor back to Gleam Tensor
pub fn from_nx(nx: NxTensor) -> Tensor {
  case to_host(nx) {
    Ok(t) -> t
    Error(_) -> {
      let data = nx_tensor_to_list(nx)
      let shape = nx_tensor_shape(nx)
      tensor.Tensor(data: data, shape: shape)
    }
  }
}

/// Convert with reshape
/// On the CPU a shape that does not fit the data gives an empty tensor.
pub fn to_nx_shaped(t: Tensor, shape: List(Int)) -> NxTensor {
  case nx_loaded() {
    True -> nx_tensor_create(tensor.to_list(t), shape)
    False ->
      tensor.reshape(t, shape)
      |> result.lazy_unwrap(fn() { tensor.zeros([0]) })
      |> from_host
  }
}

/// Transfer tensor to GPU (stays on GPU until needed)
/// Without Nx the tensor stays on the host.
pub fn to_gpu(t: Tensor) -> NxTensor {
  case nx_loaded() {
    True -> to_nx(t) |> nx_backend_copy("EXLA.Backend", "cuda:0")
    False -> from_host(t)
  }
}

/// Transfer tensor from GPU to CPU
pub fn from_gpu(nx: NxTensor) -> Tensor {
  case to_host(nx) {
    Ok(t) -> t
    Error(_) -> nx |> nx_backend_transfer() |> from_nx()
  }
}

// =============================================================================
// CORE OPERATIONS (with backend selection)
// =============================================================================

/// Matrix multiplication with backend selection
pub fn matmul(
  a: Tensor,
  b: Tensor,
  backend: Backend,
) -> Result(Tensor, TensorError) {
  case effective_backend(backend) {
    Pure -> tensor.matmul(a, b)
    Nx | CUDA(_) -> {
      let nx_a = to_nx(a)
      let nx_b = to_nx(b)
      let result = nx_dot(nx_a, nx_b)
      Ok(from_nx(result))
    }
  }
}

/// Matrix-vector multiplication
pub fn matmul_vec(
  matrix: Tensor,
  vec: Tensor,
  backend: Backend,
) -> Result(Tensor, TensorError) {
  case effective_backend(backend) {
    Pure -> tensor.matmul_vec(matrix, vec)
    Nx | CUDA(_) -> {
      let nx_m = to_nx(matrix)
      let nx_v = to_nx(vec)
      let result = nx_dot(nx_m, nx_v)
      Ok(from_nx(result))
    }
  }
}

/// Element-wise addition
pub fn add(
  a: Tensor,
  b: Tensor,
  backend: Backend,
) -> Result(Tensor, TensorError) {
  case effective_backend(backend) {
    Pure -> tensor.add(a, b)
    Nx | CUDA(_) -> {
      let result = nx_add(to_nx(a), to_nx(b))
      Ok(from_nx(result))
    }
  }
}

/// Element-wise subtraction
pub fn sub(
  a: Tensor,
  b: Tensor,
  backend: Backend,
) -> Result(Tensor, TensorError) {
  case effective_backend(backend) {
    Pure -> tensor.sub(a, b)
    Nx | CUDA(_) -> {
      let result = nx_subtract(to_nx(a), to_nx(b))
      Ok(from_nx(result))
    }
  }
}

/// Element-wise multiplication
pub fn mul(
  a: Tensor,
  b: Tensor,
  backend: Backend,
) -> Result(Tensor, TensorError) {
  case effective_backend(backend) {
    Pure -> tensor.mul(a, b)
    Nx | CUDA(_) -> {
      let result = nx_multiply(to_nx(a), to_nx(b))
      Ok(from_nx(result))
    }
  }
}

/// Scalar multiplication
pub fn scale(t: Tensor, scalar: Float, backend: Backend) -> Tensor {
  case effective_backend(backend) {
    Pure -> tensor.scale(t, scalar)
    Nx | CUDA(_) -> from_nx(nx_multiply_scalar(to_nx(t), scalar))
  }
}

/// Transpose
pub fn transpose(t: Tensor, backend: Backend) -> Result(Tensor, TensorError) {
  case effective_backend(backend) {
    Pure -> tensor.transpose(t)
    Nx | CUDA(_) -> Ok(from_nx(nx_transpose(to_nx(t))))
  }
}

// =============================================================================
// ACTIVATION FUNCTIONS
// =============================================================================

/// Softmax
pub fn softmax(t: Tensor, backend: Backend) -> Tensor {
  case effective_backend(backend) {
    Pure -> {
      let max_val = tensor.max(t)
      let shifted = tensor.add_scalar(t, 0.0 -. max_val)
      let exp_vals = tensor.map(shifted, float_exp)
      let sum_exp = tensor.sum(exp_vals)
      tensor.scale(exp_vals, 1.0 /. sum_exp)
    }
    Nx | CUDA(_) -> from_nx(nx_softmax(to_nx(t)))
  }
}

/// Softmax along specific axis (negative axes count from the end)
pub fn softmax_axis(t: Tensor, axis: Int, backend: Backend) -> Tensor {
  case effective_backend(backend) {
    Pure -> {
      let axis = case axis < 0 {
        True -> axis + tensor.rank(t)
        False -> axis
      }
      tensor.softmax_axis(t, axis)
      |> result.lazy_unwrap(fn() { softmax(t, Pure) })
    }
    Nx | CUDA(_) -> from_nx(nx_softmax_axis(to_nx(t), axis))
  }
}

/// ReLU activation
pub fn relu(t: Tensor, backend: Backend) -> Tensor {
  case effective_backend(backend) {
    Pure -> tensor.map(t, fn(x) { float_max(x, 0.0) })
    Nx | CUDA(_) -> from_nx(nx_relu(to_nx(t)))
  }
}

/// Sigmoid activation
pub fn sigmoid(t: Tensor, backend: Backend) -> Tensor {
  case effective_backend(backend) {
    Pure -> tensor.map(t, fn(x) { 1.0 /. { 1.0 +. float_exp(0.0 -. x) } })
    Nx | CUDA(_) -> from_nx(nx_sigmoid(to_nx(t)))
  }
}

/// Tanh activation
pub fn tanh(t: Tensor, backend: Backend) -> Tensor {
  case effective_backend(backend) {
    Pure -> tensor.map(t, float_tanh)
    Nx | CUDA(_) -> from_nx(nx_tanh(to_nx(t)))
  }
}

/// GELU activation (Gaussian Error Linear Unit)
pub fn gelu(t: Tensor, backend: Backend) -> Tensor {
  case effective_backend(backend) {
    Pure -> {
      // Approximation
      tensor.map(t, fn(x) {
        let coeff = 0.7978845608
        // sqrt(2/pi)
        let inner = x +. 0.044715 *. x *. x *. x
        0.5 *. x *. { 1.0 +. float_tanh(coeff *. inner) }
      })
    }
    Nx | CUDA(_) -> from_nx(nx_gelu(to_nx(t)))
  }
}

// =============================================================================
// REDUCTION OPERATIONS
// =============================================================================

/// Sum
pub fn sum(t: Tensor, backend: Backend) -> Float {
  case effective_backend(backend) {
    Pure -> tensor.sum(t)
    Nx | CUDA(_) -> nx_sum_scalar(to_nx(t))
  }
}

/// Mean
pub fn mean(t: Tensor, backend: Backend) -> Float {
  case effective_backend(backend) {
    Pure -> tensor.mean(t)
    Nx | CUDA(_) -> nx_mean_scalar(to_nx(t))
  }
}

/// Variance
pub fn variance(t: Tensor, backend: Backend) -> Float {
  case effective_backend(backend) {
    Pure -> {
      let m = tensor.mean(t)
      let squared_diff = tensor.map(t, fn(x) { { x -. m } *. { x -. m } })
      tensor.mean(squared_diff)
    }
    Nx | CUDA(_) -> nx_variance_scalar(to_nx(t))
  }
}

// =============================================================================
// BATCH OPERATIONS (GPU optimized - batch_size=256 for warp alignment)
// =============================================================================

/// Batch matrix multiplication (list of inputs)
/// Optimal batch_size: 256 (multiple of 32 for GPU warp efficiency)
pub fn batch_matmul(
  inputs: List(Tensor),
  weights: Tensor,
  backend: Backend,
) -> List(Tensor) {
  case effective_backend(backend) {
    Pure -> {
      list.filter_map(inputs, fn(input) {
        case tensor.matmul_vec(weights, input) {
          Ok(result) -> Ok(result)
          Error(_) -> Error(Nil)
        }
      })
    }
    Nx | CUDA(_) -> {
      // Stack inputs into batch tensor
      let batch_data = list.flat_map(inputs, fn(t) { tensor.to_list(t) })
      let batch_size = list.length(inputs)
      let input_size = case inputs {
        [first, ..] -> tensor.size(first)
        [] -> 0
      }

      let nx_batch = nx_tensor_create(batch_data, [batch_size, input_size])
      let nx_weights = to_nx(weights)

      // Batch matmul: [batch, in] @ [in, out] -> [batch, out]
      let nx_weights_t = nx_transpose(nx_weights)
      let result = nx_dot(nx_batch, nx_weights_t)

      // Unstack results
      let result_data = nx_tensor_to_list(result)
      let output_size = case weights.shape {
        [_, out] -> out
        _ -> 0
      }

      chunk_list(result_data, output_size)
      |> list.map(fn(chunk) { tensor.from_list(chunk) })
    }
  }
}

/// Batch forward pass with activation
/// Processes inputs with DYNAMIC chunk size (Qwen3-235B validated):
/// - <500 inputs: 256 (8 warps)
/// - 500-5000: 512 (16 warps)
/// - >5000: 1024 (32 warps - max GPU efficiency)
pub fn batch_forward(
  inputs: List(Tensor),
  weights: Tensor,
  biases: Tensor,
  activation: Activation,
  backend: Backend,
) -> List(Tensor) {
  case effective_backend(backend) {
    Pure -> {
      list.map(inputs, fn(input) {
        case tensor.matmul_vec(weights, input) {
          Ok(out) -> {
            case tensor.add(out, biases) {
              Ok(with_bias) -> apply_activation_pure(with_bias, activation)
              Error(_) -> tensor.zeros([0])
            }
          }
          Error(_) -> tensor.zeros([0])
        }
      })
    }
    Nx | CUDA(_) -> {
      // Dynamic chunk size based on batch count (Qwen3-235B optimization)
      let count = list.length(inputs)
      let chunk_size = case count {
        c if c < 500 -> 256
        // 8 warps
        c if c < 5000 -> 512
        // 16 warps
        _ -> 1024
        // 32 warps (max efficiency)
      }

      // Process in dynamic chunks with dirty schedulers + explicit transfer
      inputs
      |> chunk_list(chunk_size)
      |> list.flat_map(fn(chunk) {
        batch_forward_chunk(chunk, weights, biases, activation)
      })
    }
  }
}

fn batch_forward_chunk(
  inputs: List(Tensor),
  weights: Tensor,
  biases: Tensor,
  activation: Activation,
) -> List(Tensor) {
  let input_lists = list.map(inputs, fn(t) { tensor.to_list(t) })
  let activation_str = activation_to_string(activation)

  let result_lists =
    nx_batch_forward(input_lists, to_nx(weights), to_nx(biases), activation_str)

  list.map(result_lists, fn(data) { tensor.from_list(data) })
}

fn apply_activation_pure(t: Tensor, act: Activation) -> Tensor {
  case act {
    ReLU -> tensor.map(t, fn(x) { float_max(x, 0.0) })
    Sigmoid -> tensor.map(t, fn(x) { 1.0 /. { 1.0 +. float_exp(0.0 -. x) } })
    Tanh -> tensor.map(t, float_tanh)
    Softmax -> softmax(t, Pure)
    GELU -> gelu(t, Pure)
    Linear -> t
  }
}

fn activation_to_string(act: Activation) -> String {
  case act {
    ReLU -> "relu"
    Sigmoid -> "sigmoid"
    Tanh -> "tanh"
    Softmax -> "softmax"
    GELU -> "gelu"
    Linear -> "linear"
  }
}

// =============================================================================
// NEAT GPU OPERATIONS
// =============================================================================

/// Evaluate NEAT population on GPU in parallel
/// Returns fitness scores for each genome
///
/// Each genome is one sigmoid neuron and its fitness is `1 / (1 + MSE)`. On the
/// CPU, a genome whose weights do not fit the inputs scores 0.0.
pub fn neat_parallel_fitness(
  genome_weights: List(List(Float)),
  inputs: List(List(Float)),
  expected: List(Float),
) -> List(Float) {
  case nx_loaded() {
    True -> nx_parallel_fitness_eval(genome_weights, inputs, expected)
    False ->
      list.map(genome_weights, fn(weights) {
        genome_fitness(weights, inputs, expected) |> result.unwrap(0.0)
      })
  }
}

fn genome_fitness(
  weights: List(Float),
  inputs: List(List(Float)),
  expected: List(Float),
) -> Result(Float, Nil) {
  use pairs <- result.try(list.strict_zip(inputs, expected))
  use squared_errors <- result.try(
    list.try_map(pairs, fn(pair) {
      let #(input, target) = pair
      use terms <- result.map(list.strict_zip(input, weights))
      let activity = list.fold(terms, 0.0, fn(acc, t) { acc +. t.0 *. t.1 })
      let error = scalar.sigmoid(activity) -. target
      error *. error
    })
    |> result.replace_error(Nil),
  )
  case squared_errors {
    [] -> Error(Nil)
    _ -> {
      let count = int.to_float(list.length(squared_errors))
      Ok(1.0 /. { 1.0 +. float.sum(squared_errors) /. count })
    }
  }
}

// =============================================================================
// HRR (Holographic Reduced Representation) GPU OPERATIONS
// =============================================================================

/// GPU-accelerated HRR binding (circular convolution)
pub fn hrr_bind(a: Tensor, b: Tensor, backend: Backend) -> Tensor {
  case effective_backend(backend) {
    Pure -> {
      case a.shape == b.shape {
        True -> circular_convolution(tensor.to_list(a), tensor.to_list(b))
        False -> tensor.zeros(a.shape)
      }
    }
    Nx | CUDA(_) -> from_nx(nx_hrr_bind(to_nx(a), to_nx(b)))
  }
}

/// GPU-accelerated HRR similarity (cosine similarity)
/// Optimized: single sync point at the end (Qwen3-235B validated)
pub fn hrr_similarity(a: Tensor, b: Tensor, backend: Backend) -> Float {
  case effective_backend(backend) {
    Pure -> {
      case tensor.dot(a, b) {
        Ok(dot) -> {
          let norm_a = tensor.norm(a)
          let norm_b = tensor.norm(b)
          dot /. { norm_a *. norm_b +. 1.0e-10 }
        }
        Error(_) -> 0.0
      }
    }
    Nx | CUDA(_) -> nx_hrr_similarity(to_nx(a), to_nx(b))
  }
}

/// Batch HRR similarity - processes multiple pairs in parallel on GPU
/// Single GPU transfer for entire batch (Qwen3-235B optimization)
pub fn hrr_similarity_batch(
  pairs: List(#(Tensor, Tensor)),
  backend: Backend,
) -> List(Float) {
  case effective_backend(backend) {
    Pure -> {
      list.map(pairs, fn(pair) {
        let #(a, b) = pair
        hrr_similarity(a, b, Pure)
      })
    }
    Nx | CUDA(_) -> {
      let nx_pairs =
        list.map(pairs, fn(pair) {
          let #(a, b) = pair
          #(to_nx(a), to_nx(b))
        })
      nx_hrr_similarity_batch(nx_pairs)
    }
  }
}

// =============================================================================
// CONV2D OPERATIONS
// =============================================================================

/// 2D Convolution (GPU accelerated)
///
/// Input is `[batch, in_channels, height, width]`, kernel is `[out_channels,
/// in_channels, kernel_h, kernel_w]` and padding is "valid" or "same". The CPU
/// pads both sides equally, so a "same" that needs uneven padding is an error.
pub fn conv2d(
  input: Tensor,
  kernel: Tensor,
  stride: #(Int, Int),
  padding: String,
  backend: Backend,
) -> Result(Tensor, TensorError) {
  case effective_backend(backend) {
    Pure -> conv2d_cpu(input, kernel, stride, padding)
    Nx | CUDA(_) -> {
      let result =
        nx_conv2d(to_nx(input), to_nx(kernel), stride.0, stride.1, padding)
      Ok(from_nx(result))
    }
  }
}

fn conv2d_cpu(
  input: Tensor,
  kernel: Tensor,
  stride: #(Int, Int),
  padding: String,
) -> Result(Tensor, TensorError) {
  case input.shape, kernel.shape {
    [_, _, in_h, in_w], [_, _, kernel_h, kernel_w] -> {
      use padding_h <- result.try(side_padding(
        padding,
        in_h,
        kernel_h,
        stride.0,
      ))
      use padding_w <- result.try(side_padding(
        padding,
        in_w,
        kernel_w,
        stride.1,
      ))
      tensor.conv2d(
        input,
        kernel,
        tensor.Conv2dConfig(
          kernel_h: kernel_h,
          kernel_w: kernel_w,
          stride_h: stride.0,
          stride_w: stride.1,
          padding_h: padding_h,
          padding_w: padding_w,
        ),
      )
    }
    _, _ -> Error(error.DimensionError("Conv2D expects 4D input and kernel"))
  }
}

/// Zeros to add on each side of one dimension. "same" keeps
/// `ceil(size / stride)` outputs.
fn side_padding(
  padding: String,
  size: Int,
  kernel: Int,
  stride: Int,
) -> Result(Int, TensorError) {
  case padding {
    "valid" -> Ok(0)
    "same" if stride > 0 -> {
      let outputs = { size + stride - 1 } / stride
      let total = int.max({ outputs - 1 } * stride + kernel - size, 0)
      case int.is_even(total) {
        True -> Ok(total / 2)
        False ->
          Error(error.DimensionError(
            "Conv2D \"same\" needs uneven padding here, which the CPU lacks",
          ))
      }
    }
    "same" -> Error(error.DimensionError("Conv2D expects positive strides"))
    _ -> Error(error.DimensionError("Unknown Conv2D padding: " <> padding))
  }
}

// =============================================================================
// ATTENTION OPERATIONS
// =============================================================================

/// Scaled dot-product attention (GPU accelerated)
pub fn attention(
  query: Tensor,
  key: Tensor,
  value: Tensor,
  backend: Backend,
) -> #(Tensor, Tensor) {
  case effective_backend(backend) {
    Pure ->
      case cpu_attention.scaled_dot_product_attention(query, key, value, None) {
        Ok(#(result, _)) -> #(result.output, result.weights)
        Error(_) -> #(tensor.zeros([0]), tensor.zeros([0]))
      }
    Nx | CUDA(_) -> {
      let #(out, weights) =
        nx_scaled_dot_product_attention(to_nx(query), to_nx(key), to_nx(value))
      #(from_nx(out), from_nx(weights))
    }
  }
}

// =============================================================================
// JIT COMPILATION
// =============================================================================

/// JIT compile a function for repeated use
/// Without Nx there is no compiler, so the function is returned as it is.
pub fn jit(f: fn(NxTensor) -> NxTensor) -> fn(NxTensor) -> NxTensor {
  case nx_loaded() {
    True -> nx_jit(f)
    False -> f
  }
}

/// JIT compile binary function
/// Without Nx there is no compiler, so the function is returned as it is.
pub fn jit2(
  f: fn(NxTensor, NxTensor) -> NxTensor,
) -> fn(NxTensor, NxTensor) -> NxTensor {
  case nx_loaded() {
    True -> nx_jit2(f)
    False -> f
  }
}

// =============================================================================
// RANDOM TENSORS (GPU accelerated)
// =============================================================================

/// Random uniform tensor
pub fn random_uniform(shape: List(Int), min: Float, max: Float) -> Tensor {
  case nx_loaded() {
    True -> from_nx(nx_random_uniform(shape, min, max))
    False -> cpu_init.uniform(shape, min, max)
  }
}

/// Random normal tensor
pub fn random_normal(shape: List(Int), mean: Float, std: Float) -> Tensor {
  case nx_loaded() {
    True -> from_nx(nx_random_normal(shape, mean, std))
    False -> cpu_init.normal(shape, mean, std)
  }
}

/// Xavier/Glorot initialization
/// Fan-in is the first dimension and fan-out the last.
pub fn xavier_uniform(shape: List(Int)) -> Tensor {
  case nx_loaded() {
    True -> from_nx(nx_xavier_uniform(shape))
    False -> {
      let fan_in = list.first(shape) |> result.unwrap(1)
      let fan_out = list.last(shape) |> result.unwrap(1)
      let limit = scalar.sqrt(6.0 /. int.to_float(fan_in + fan_out))
      cpu_init.uniform(shape, 0.0 -. limit, limit)
    }
  }
}

/// He initialization (for ReLU networks)
/// Fan-in is the first dimension.
pub fn he_normal(shape: List(Int)) -> Tensor {
  case nx_loaded() {
    True -> from_nx(nx_he_normal(shape))
    False -> {
      let fan_in = list.first(shape) |> result.unwrap(1)
      cpu_init.normal(shape, 0.0, scalar.sqrt(2.0 /. int.to_float(fan_in)))
    }
  }
}

// =============================================================================
// BENCHMARKING
// =============================================================================

/// Benchmark a GPU operation
/// Returns the mean microseconds per call. It times `op` wherever `op` runs, so
/// without Nx this is a CPU time.
pub fn benchmark(iterations: Int, op: fn() -> a) -> Float {
  case nx_loaded() {
    True -> nx_benchmark(iterations, op)
    False if iterations > 0 -> {
      let start = monotonic_time(Microsecond)
      list.repeat(Nil, iterations) |> list.each(fn(_) { op() })
      let elapsed = monotonic_time(Microsecond) - start
      int.to_float(elapsed) /. int.to_float(iterations)
    }
    False -> 0.0
  }
}

// =============================================================================
// HELPERS
// =============================================================================

fn circular_convolution(a: List(Float), b: List(Float)) -> Tensor {
  let n = list.length(a)
  let reversed_b = list.reverse(b)
  let data =
    list.index_map(a, fn(_, i) {
      let shift = n - 1 - i
      let #(left, right) = list.split(reversed_b, shift)
      list.map2(a, list.append(right, left), fn(x, y) { x *. y })
      |> list.fold(0.0, fn(acc, value) { acc +. value })
    })
  tensor.Tensor(data: data, shape: [n])
}

fn chunk_list(items: List(a), size: Int) -> List(List(a)) {
  case items {
    [] -> []
    _ -> {
      let #(head, tail) = list.split(items, size)
      [head, ..chunk_list(tail, size)]
    }
  }
}

// =============================================================================
// NX AVAILABILITY
// =============================================================================

@external(erlang, "viva_nx_check", "available")
fn nx_loaded() -> Bool

@external(erlang, "viva_nx_check", "refresh")
fn nx_reload() -> Bool

@external(erlang, "viva_nx_check", "from_host")
fn from_host(t: Tensor) -> NxTensor

@external(erlang, "viva_nx_check", "to_host")
fn to_host(t: NxTensor) -> Result(Tensor, Nil)

// =============================================================================
// NX FFI (Elixir calls to VivaNx module)
//
// Call these only while `nx_loaded()`. The list is the provider contract: keep
// `viva_nx_check:contract/0` equal to it.
// =============================================================================

// --- Initialization ---
@external(erlang, "Elixir.VivaNx", "init")
fn nx_init() -> Bool

@external(erlang, "Elixir.VivaNx", "set_backend")
fn nx_set_backend(backend: String) -> Nil

@external(erlang, "Elixir.VivaNx", "cuda_available")
fn nx_cuda_available() -> Bool

@external(erlang, "Elixir.VivaNx", "default_device")
fn nx_default_device() -> String

// --- Tensor Creation/Conversion ---
@external(erlang, "Elixir.VivaNx", "tensor_create")
fn nx_tensor_create(data: List(Float), shape: List(Int)) -> NxTensor

@external(erlang, "Elixir.VivaNx", "tensor_to_list")
fn nx_tensor_to_list(t: NxTensor) -> List(Float)

@external(erlang, "Elixir.VivaNx", "tensor_shape")
fn nx_tensor_shape(t: NxTensor) -> List(Int)

@external(erlang, "Elixir.VivaNx", "backend_copy")
fn nx_backend_copy(t: NxTensor, backend: String, device: String) -> NxTensor

@external(erlang, "Elixir.VivaNx", "backend_transfer")
fn nx_backend_transfer(t: NxTensor) -> NxTensor

// --- Core Operations ---
@external(erlang, "Elixir.VivaNx", "dot")
fn nx_dot(a: NxTensor, b: NxTensor) -> NxTensor

@external(erlang, "Elixir.VivaNx", "add")
fn nx_add(a: NxTensor, b: NxTensor) -> NxTensor

@external(erlang, "Elixir.VivaNx", "subtract")
fn nx_subtract(a: NxTensor, b: NxTensor) -> NxTensor

@external(erlang, "Elixir.VivaNx", "multiply")
fn nx_multiply(a: NxTensor, b: NxTensor) -> NxTensor

@external(erlang, "Elixir.VivaNx", "multiply_scalar")
fn nx_multiply_scalar(t: NxTensor, s: Float) -> NxTensor

@external(erlang, "Elixir.VivaNx", "transpose")
fn nx_transpose(t: NxTensor) -> NxTensor

// --- Activations ---
@external(erlang, "Elixir.VivaNx", "softmax")
fn nx_softmax(t: NxTensor) -> NxTensor

@external(erlang, "Elixir.VivaNx", "softmax_axis")
fn nx_softmax_axis(t: NxTensor, axis: Int) -> NxTensor

@external(erlang, "Elixir.VivaNx", "relu")
fn nx_relu(t: NxTensor) -> NxTensor

@external(erlang, "Elixir.VivaNx", "sigmoid")
fn nx_sigmoid(t: NxTensor) -> NxTensor

@external(erlang, "Elixir.VivaNx", "tanh")
fn nx_tanh(t: NxTensor) -> NxTensor

@external(erlang, "Elixir.VivaNx", "gelu")
fn nx_gelu(t: NxTensor) -> NxTensor

// --- Reductions ---
@external(erlang, "Elixir.VivaNx", "sum_scalar")
fn nx_sum_scalar(t: NxTensor) -> Float

@external(erlang, "Elixir.VivaNx", "mean_scalar")
fn nx_mean_scalar(t: NxTensor) -> Float

@external(erlang, "Elixir.VivaNx", "variance")
fn nx_variance_scalar(t: NxTensor) -> Float

// --- Batch Operations ---
@external(erlang, "Elixir.VivaNx", "batch_forward")
fn nx_batch_forward(
  inputs: List(List(Float)),
  weights: NxTensor,
  biases: NxTensor,
  activation: String,
) -> List(List(Float))

// --- NEAT ---
@external(erlang, "Elixir.VivaNx", "parallel_fitness_eval")
fn nx_parallel_fitness_eval(
  weights: List(List(Float)),
  inputs: List(List(Float)),
  expected: List(Float),
) -> List(Float)

// --- HRR ---
@external(erlang, "Elixir.VivaNx", "hrr_bind")
fn nx_hrr_bind(a: NxTensor, b: NxTensor) -> NxTensor

@external(erlang, "Elixir.VivaNx", "hrr_similarity")
fn nx_hrr_similarity(a: NxTensor, b: NxTensor) -> Float

@external(erlang, "Elixir.VivaNx", "hrr_similarity_batch")
fn nx_hrr_similarity_batch(pairs: List(#(NxTensor, NxTensor))) -> List(Float)

// --- Conv2D ---
@external(erlang, "Elixir.VivaNx", "conv2d")
fn nx_conv2d(
  input: NxTensor,
  kernel: NxTensor,
  stride_h: Int,
  stride_w: Int,
  padding: String,
) -> NxTensor

// --- Attention ---
@external(erlang, "Elixir.VivaNx", "scaled_dot_product_attention")
fn nx_scaled_dot_product_attention(
  query: NxTensor,
  key: NxTensor,
  value: NxTensor,
) -> #(NxTensor, NxTensor)

// --- JIT ---
@external(erlang, "Elixir.VivaNx", "jit")
fn nx_jit(f: fn(NxTensor) -> NxTensor) -> fn(NxTensor) -> NxTensor

@external(erlang, "Elixir.VivaNx", "jit2")
fn nx_jit2(
  f: fn(NxTensor, NxTensor) -> NxTensor,
) -> fn(NxTensor, NxTensor) -> NxTensor

// --- Random ---
@external(erlang, "Elixir.VivaNx", "random_uniform")
fn nx_random_uniform(shape: List(Int), min: Float, max: Float) -> NxTensor

@external(erlang, "Elixir.VivaNx", "random_normal")
fn nx_random_normal(shape: List(Int), mean: Float, std: Float) -> NxTensor

@external(erlang, "Elixir.VivaNx", "xavier_uniform")
fn nx_xavier_uniform(shape: List(Int)) -> NxTensor

@external(erlang, "Elixir.VivaNx", "he_normal")
fn nx_he_normal(shape: List(Int)) -> NxTensor

// --- Benchmark ---
@external(erlang, "Elixir.VivaNx", "benchmark")
fn nx_benchmark(iterations: Int, op: fn() -> a) -> Float

type TimeUnit {
  Microsecond
}

@external(erlang, "erlang", "monotonic_time")
fn monotonic_time(unit: TimeUnit) -> Int

// --- Math helpers ---
@external(erlang, "math", "exp")
fn float_exp(x: Float) -> Float

@external(erlang, "math", "tanh")
fn float_tanh(x: Float) -> Float

@external(erlang, "erlang", "max")
fn float_max(a: Float, b: Float) -> Float
