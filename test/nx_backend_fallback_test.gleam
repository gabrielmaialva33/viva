//// The Nx/EXLA provider is optional and not part of this repository. Without it
//// every `nx_backend` function must still answer, with the CPU result.

import gleam/float
import gleam/list
import gleeunit/should
import viva/neural/activation
import viva/neural/conv
import viva/neural/network
import viva/neural/network_accelerated
import viva/neural/nx_backend.{CUDA, Nx, Pure}
import viva_tensor/tensor.{type Tensor, Tensor}

@external(erlang, "nx_provider_ffi", "with_complete_provider")
fn with_complete_provider(body: fn() -> a) -> a

@external(erlang, "nx_provider_ffi", "with_partial_provider")
fn with_partial_provider(body: fn() -> a) -> a

fn assert_close(actual: List(Float), expected: List(Float)) -> Nil {
  list.length(actual) |> should.equal(list.length(expected))
  list.zip(actual, expected)
  |> list.each(fn(pair) {
    float.loosely_equals(pair.0, pair.1, 0.000001) |> should.be_true
  })
}

fn square() -> Tensor {
  Tensor(data: [1.0, 2.0, 3.0, 4.0], shape: [2, 2])
}

fn wide() -> Tensor {
  Tensor(data: [1.0, -2.0, 0.5, 3.0, 0.0, -1.0], shape: [2, 3])
}

/// Deterministic data, so both backends see the same non-trivial input.
fn wave(shape: List(Int)) -> Tensor {
  let size = list.fold(shape, 1, fn(acc, dim) { acc * dim })
  let data =
    list.repeat(Nil, size)
    |> list.index_map(fn(_, i) {
      let assert Ok(value) = float.modulo(float_of(i) *. 0.37, 2.0)
      value -. 1.0
    })
  Tensor(data: data, shape: shape)
}

@external(erlang, "erlang", "float")
fn float_of(i: Int) -> Float

// =============================================================================
// DEVICE AND CONVERSION
// =============================================================================

pub fn nx_device_queries_report_cpu_without_provider_test() {
  nx_backend.init() |> should.be_false
  nx_backend.cuda_available() |> should.be_false
  nx_backend.default_device() |> should.equal("cpu")
  nx_backend.set_backend("cpu") |> should.equal(Nil)
  nx_backend.effective_backend(Nx) |> should.equal(Pure)
  nx_backend.effective_backend(CUDA(0)) |> should.equal(Pure)
}

pub fn nx_conversions_round_trip_on_the_host_test() {
  let t = wide()
  nx_backend.to_nx(t) |> nx_backend.from_nx |> should.equal(t)
  nx_backend.to_gpu(t) |> nx_backend.from_gpu |> should.equal(t)
  nx_backend.to_nx_shaped(t, [3, 2])
  |> nx_backend.from_nx
  |> should.equal(Tensor(data: tensor.to_list(t), shape: [3, 2]))
}

pub fn nx_conversion_with_impossible_shape_is_empty_test() {
  nx_backend.to_nx_shaped(wide(), [4, 4])
  |> nx_backend.from_nx
  |> should.equal(tensor.zeros([0]))
}

// =============================================================================
// OPERATIONS
// =============================================================================

pub fn nx_matmul_falls_back_to_the_cpu_result_test() {
  let b = Tensor(data: [5.0, 6.0, 7.0, 8.0], shape: [2, 2])
  use backend <- list.each([Nx, CUDA(0)])
  let assert Ok(result) = nx_backend.matmul(square(), b, backend)
  result |> should.equal(Tensor(data: [19.0, 22.0, 43.0, 50.0], shape: [2, 2]))
}

pub fn nx_operations_match_pure_test() {
  let a = square()
  let b = Tensor(data: [0.5, -1.0, 2.0, 0.0], shape: [2, 2])
  let v = tensor.from_list([1.0, -1.0])
  use backend <- list.each([Nx, CUDA(0)])

  nx_backend.matmul_vec(a, v, backend)
  |> should.equal(nx_backend.matmul_vec(a, v, Pure))
  nx_backend.add(a, b, backend) |> should.equal(nx_backend.add(a, b, Pure))
  nx_backend.sub(a, b, backend) |> should.equal(nx_backend.sub(a, b, Pure))
  nx_backend.mul(a, b, backend) |> should.equal(nx_backend.mul(a, b, Pure))
  nx_backend.scale(a, 0.5, backend)
  |> should.equal(nx_backend.scale(a, 0.5, Pure))
  nx_backend.transpose(wide(), backend)
  |> should.equal(nx_backend.transpose(wide(), Pure))

  [
    nx_backend.softmax,
    nx_backend.relu,
    nx_backend.sigmoid,
    nx_backend.tanh,
    nx_backend.gelu,
  ]
  |> list.each(fn(op) { op(wide(), backend) |> should.equal(op(wide(), Pure)) })

  [nx_backend.sum, nx_backend.mean, nx_backend.variance]
  |> list.each(fn(op) { op(wide(), backend) |> should.equal(op(wide(), Pure)) })

  nx_backend.hrr_bind(v, v, backend)
  |> should.equal(nx_backend.hrr_bind(v, v, Pure))
  nx_backend.hrr_similarity(v, v, backend)
  |> should.equal(nx_backend.hrr_similarity(v, v, Pure))
  nx_backend.hrr_similarity_batch([#(v, v)], backend)
  |> should.equal([nx_backend.hrr_similarity(v, v, Pure)])
}

pub fn nx_shape_mismatch_is_an_error_test() {
  use backend <- list.each([Nx, CUDA(0)])
  nx_backend.matmul(wide(), wide(), backend) |> should.be_error
  nx_backend.matmul_vec(wide(), tensor.zeros([2]), backend) |> should.be_error
  nx_backend.add(square(), wide(), backend) |> should.be_error
}

pub fn nx_batch_operations_keep_one_output_per_input_test() {
  let inputs = [
    tensor.from_list([1.0, 0.0, 0.0]),
    tensor.from_list([0.0, 1.0, 1.0]),
  ]
  let biases = tensor.from_list([1.0, -1.0])
  use backend <- list.each([Nx, CUDA(0)])

  nx_backend.batch_matmul(inputs, wide(), backend)
  |> list.map(tensor.to_list)
  |> should.equal([[1.0, 3.0], [-1.5, -1.0]])

  nx_backend.batch_forward(inputs, wide(), biases, nx_backend.ReLU, backend)
  |> list.map(tensor.to_list)
  |> should.equal([[2.0, 2.0], [0.0, 0.0]])
}

pub fn nx_softmax_axis_normalises_each_row_test() {
  let t = Tensor(data: [0.0, 0.0, 1.0, 3.0], shape: [2, 2])
  let expected = [0.5, 0.5, 0.11920292, 0.88079708]
  use backend <- list.each([Pure, Nx, CUDA(0)])
  let result = nx_backend.softmax_axis(t, 1, backend)
  result.shape |> should.equal([2, 2])
  assert_close(tensor.to_list(result), expected)
  // Negative axes count from the end, as in Nx.
  nx_backend.softmax_axis(t, -1, backend) |> should.equal(result)
}

pub fn nx_attention_is_scaled_and_normalised_per_query_test() {
  let query = Tensor(data: [1.0, 0.0, 0.0, 1.0], shape: [2, 2])
  let value = Tensor(data: [1.0, 0.0], shape: [2, 1])
  use backend <- list.each([Pure, Nx, CUDA(0)])
  let #(output, weights) = nx_backend.attention(query, query, value, backend)
  // softmax([1 / sqrt(2), 0])
  assert_close(tensor.to_list(weights), [
    0.66976155, 0.33023845, 0.33023845, 0.66976155,
  ])
  output.shape |> should.equal([2, 1])
  assert_close(tensor.to_list(output), [0.66976155, 0.33023845])
}

pub fn nx_conv2d_runs_on_the_cpu_test() {
  let input =
    Tensor(data: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], shape: [
      1, 1, 3, 3,
    ])
  let ones = fn(k) { tensor.ones([1, 1, k, k]) }
  use backend <- list.each([Pure, Nx, CUDA(0)])

  let assert Ok(valid) =
    nx_backend.conv2d(input, ones(2), #(1, 1), "valid", backend)
  valid
  |> should.equal(Tensor(data: [12.0, 16.0, 24.0, 28.0], shape: [1, 1, 2, 2]))

  let assert Ok(same) =
    nx_backend.conv2d(input, ones(3), #(1, 1), "same", backend)
  same
  |> should.equal(
    Tensor(data: [12.0, 21.0, 16.0, 27.0, 45.0, 33.0, 24.0, 39.0, 28.0], shape: [
      1,
      1,
      3,
      3,
    ]),
  )

  // An even kernel needs uneven padding, which the CPU convolution lacks.
  nx_backend.conv2d(input, ones(2), #(1, 1), "same", backend) |> should.be_error
  nx_backend.conv2d(input, ones(2), #(1, 1), "circular", backend)
  |> should.be_error
  nx_backend.conv2d(input, ones(2), #(0, 1), "same", backend) |> should.be_error
}

pub fn nx_neat_fitness_scores_each_genome_test() {
  let inputs = [[1.0, 2.0], [3.0, 4.0]]
  let assert [perfect, off, malformed] =
    nx_backend.neat_parallel_fitness(
      [[0.0, 0.0], [100.0, 100.0], [1.0]],
      inputs,
      [0.5, 0.5],
    )
  perfect |> should.equal(1.0)
  // Output 1.0 against 0.5: 1 / (1 + 0.25)
  assert_close([off], [0.8])
  malformed |> should.equal(0.0)
}

pub fn nx_random_tensors_have_the_requested_shape_and_range_test() {
  let uniform = nx_backend.random_uniform([4, 5], -2.0, 3.0)
  uniform.shape |> should.equal([4, 5])
  tensor.to_list(uniform) |> list.length |> should.equal(20)
  tensor.to_list(uniform)
  |> list.all(fn(x) { x >=. -2.0 && x <=. 3.0 })
  |> should.be_true

  // sqrt(6 / (2 + 4)) = 1
  let xavier = nx_backend.xavier_uniform([2, 4])
  xavier.shape |> should.equal([2, 4])
  tensor.to_list(xavier)
  |> list.all(fn(x) { x >=. -1.0 && x <=. 1.0 })
  |> should.be_true

  nx_backend.random_normal([3], 7.0, 0.0)
  |> tensor.to_list
  |> should.equal([7.0, 7.0, 7.0])
  nx_backend.he_normal([3, 2]).shape |> should.equal([3, 2])
}

pub fn nx_jit_and_benchmark_run_the_function_test() {
  let t = nx_backend.to_nx(square())
  nx_backend.jit(fn(x) { x })(t) |> nx_backend.from_nx |> should.equal(square())
  nx_backend.jit2(fn(_, y) { y })(nx_backend.to_nx(wide()), t)
  |> nx_backend.from_nx
  |> should.equal(square())
  { nx_backend.benchmark(3, fn() { tensor.sum(square()) }) >=. 0.0 }
  |> should.be_true
  nx_backend.benchmark(0, fn() { Nil }) |> should.equal(0.0)
}

// =============================================================================
// CALLERS
// =============================================================================

pub fn conv_forward_auto_large_input_matches_cpu_test() {
  let layer =
    conv.from_weights(
      wave([2, 1, 3, 3]),
      tensor.from_list([0.25, -0.5]),
      1,
      2,
      3,
      3,
      1,
      1,
      conv.Valid,
      activation.ReLU,
    )
  let input = wave([1, 1, 64, 64])
  let assert Ok(expected) = conv.forward(layer, input)
  let assert Ok(#(output, _)) = conv.forward_auto(layer, input)
  output.shape |> should.equal([1, 2, 62, 62])
  output |> should.equal({ expected.0 })
  { tensor.sum(output) >. 0.0 } |> should.be_true

  use backend <- list.each([Nx, CUDA(0)])
  conv.forward_with_backend(layer, input, backend) |> should.equal(Ok(expected))
}

pub fn conv_backward_with_backend_matches_cpu_test() {
  let layer = conv.new(1, 2, 3, 1, conv.Same, activation.Tanh)
  let assert Ok(#(output, cache)) = conv.forward(layer, wave([2, 1, 5, 5]))
  let upstream = tensor.ones(output.shape)
  use backend <- list.each([Nx, CUDA(0)])
  conv.backward_with_backend(layer, cache, upstream, backend)
  |> should.equal(conv.backward(layer, cache, upstream))
}

pub fn network_accelerated_matches_cpu_network_test() {
  let assert Ok(net) = network.viva_brain(3, 2)
  let input = tensor.from_list([0.3, -0.2, 0.9])
  let batch = [input, tensor.from_list([1.0, 0.0, -1.0])]
  let assert Ok(#(output, cache)) = network.forward(net, input)
  let assert Ok(gradients) = network.backward(net, cache, output)

  use backend <- list.each([Nx, CUDA(0)])
  network_accelerated.forward_with_backend(net, input, backend)
  |> should.equal(Ok(#(output, cache)))
  network_accelerated.predict_batch_with_backend(net, batch, backend)
  |> should.equal(network.predict_batch(net, batch))
  network_accelerated.backward_with_backend(net, cache, output, backend)
  |> should.equal(Ok(gradients))
  network_accelerated.update_sgd_with_backend(net, gradients, 0.1, backend)
  |> should.equal(network.update_sgd(net, gradients, 0.1))
}

// =============================================================================
// OPTIONAL PROVIDER
// =============================================================================

pub fn nx_complete_provider_is_used_when_loaded_test() {
  with_complete_provider(fn() {
    nx_backend.init() |> should.be_true
    nx_backend.cuda_available() |> should.be_true
    nx_backend.default_device() |> should.equal("cuda:0")
    nx_backend.effective_backend(Nx) |> should.equal(Nx)
    nx_backend.effective_backend(Pure) |> should.equal(Pure)
    nx_backend.sum(square(), Nx) |> should.equal(42.0)
    nx_backend.sum(square(), Pure) |> should.equal(10.0)
  })
  nx_backend.cuda_available() |> should.be_false
}

pub fn nx_incomplete_provider_is_refused_test() {
  use <- with_partial_provider
  nx_backend.init() |> should.be_false
  nx_backend.effective_backend(Nx) |> should.equal(Pure)
  nx_backend.sum(square(), Nx) |> should.equal(10.0)
}
