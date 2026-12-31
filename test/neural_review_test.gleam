import gleam/float
import gleam/int
import gleam/list
import gleam/option
import gleeunit/should
import viva/neural/activation
import viva/neural/attention
import viva/neural/layer
import viva/neural/neat
import viva/neural/network
import viva/neural/normalization
import viva/neural/nx_backend
import viva/neural/recurrent
import viva/neural/serialize
import viva/neural/train
import viva_tensor/tensor

pub fn zero_gradients_match_dense_weight_layout_test() {
  let dense = layer.dense(3, 2, activation.Linear)
  let gradients = layer.zero_gradients(dense)
  should.equal(gradients.d_weights.shape, dense.weights.shape)
}

pub fn custom_dense_supports_non_square_weights_test() {
  let assert Ok(dense) =
    layer.dense_with_weights(
      tensor.Tensor(data: [0.1, -0.2, 0.3, -0.4, 0.5, 0.6], shape: [2, 3]),
      tensor.from_list([0.05, -0.1]),
      activation.Linear,
    )
  let assert Ok(output) =
    layer.predict(dense, tensor.from_list([0.2, -0.3, 0.4]))
  let assert [first, second] = tensor.to_list(output)
  should.be_true(float.loosely_equals(first, 0.25, 0.000001))
  should.be_true(float.loosely_equals(second, -0.09, 0.000001))
}

pub fn compact_serialization_roundtrip_supports_non_square_network_test() {
  let assert Ok(net) = network.new([2, 1], activation.Linear, activation.Linear)
  let flat = serialize.network_to_weights(net)
  let assert Ok(restored) =
    serialize.network_from_weights(
      [2, 1],
      activation.Linear,
      activation.Linear,
      flat,
    )
  let input = tensor.from_list([0.25, -0.5])
  should.equal(network.predict(restored, input), network.predict(net, input))
}

const epsilon: Float = 0.0001

fn perturb(data: List(Float), index: Int, delta: Float) -> List(Float) {
  list.index_map(data, fn(value, i) {
    case i == index {
      True -> value +. delta
      False -> value
    }
  })
}

fn finite_difference(f: fn(Float) -> Float, x: Float) -> Float {
  { f(x +. epsilon) -. f(x -. epsilon) } /. { 2.0 *. epsilon }
}

fn assert_close(actual: List(Float), expected: List(Float), tolerance: Float) {
  should.equal(list.length(actual), list.length(expected))
  list.map2(actual, expected, fn(a, b) {
    should.be_true(float.absolute_value(a -. b) <. tolerance)
  })
}

fn dense_loss(
  weights: List(Float),
  biases: List(Float),
  input: List(Float),
  target: tensor.Tensor,
) -> Float {
  let assert Ok(dense) =
    layer.dense_with_weights(
      tensor.Tensor(data: weights, shape: [2, 3]),
      tensor.Tensor(data: biases, shape: [2]),
      activation.Tanh,
    )
  let assert Ok(net) = network.from_layers([dense])
  let assert Ok(output) = network.predict(net, tensor.from_list(input))
  let assert Ok(loss) = train.compute_loss(output, target, train.MSE)
  loss.loss
}

pub fn dense_backward_matches_finite_differences_test() {
  let weights = [0.1, -0.2, 0.3, -0.4, 0.5, 0.6]
  let biases = [0.05, -0.1]
  let input = [0.2, -0.3, 0.4]
  let target = tensor.from_list([0.7, -0.2])
  let assert Ok(dense) =
    layer.dense_with_weights(
      tensor.Tensor(data: weights, shape: [2, 3]),
      tensor.Tensor(data: biases, shape: [2]),
      activation.Tanh,
    )
  let assert Ok(net) = network.from_layers([dense])
  let assert Ok(#(output, cache)) =
    network.forward(net, tensor.from_list(input))
  let assert Ok(loss) = train.compute_loss(output, target, train.MSE)
  let assert Ok(gradients) = network.backward(net, cache, loss.gradient)
  let assert [gradient] = gradients.layer_gradients

  let numeric_weights =
    list.index_map(weights, fn(w, i) {
      finite_difference(
        fn(x) { dense_loss(perturb(weights, i, x -. w), biases, input, target) },
        w,
      )
    })
  let numeric_biases =
    list.index_map(biases, fn(b, i) {
      finite_difference(
        fn(x) { dense_loss(weights, perturb(biases, i, x -. b), input, target) },
        b,
      )
    })
  let numeric_input =
    list.index_map(input, fn(v, i) {
      finite_difference(
        fn(x) { dense_loss(weights, biases, perturb(input, i, x -. v), target) },
        v,
      )
    })

  assert_close(tensor.to_list(gradient.d_weights), numeric_weights, 0.0002)
  assert_close(tensor.to_list(gradient.d_biases), numeric_biases, 0.0002)
  assert_close(tensor.to_list(gradient.d_input), numeric_input, 0.0002)
}

pub fn pure_hrr_bind_computes_circular_convolution_test() {
  let a = tensor.from_list([1.0, 2.0, 3.0])
  let b = tensor.from_list([4.0, 5.0, 6.0])
  let bound = nx_backend.hrr_bind(a, b, nx_backend.Pure)
  should.equal(tensor.to_list(bound), [31.0, 31.0, 28.0])
}

pub fn lstm_sequence_propagates_invalid_step_test() {
  let cell = recurrent.lstm_new(2, 1)
  let state = recurrent.lstm_init_state(1)
  let inputs = [tensor.zeros([2]), tensor.zeros([3])]
  should.be_error(recurrent.lstm_sequence(cell, inputs, state))
}

pub fn gru_sequence_propagates_invalid_step_test() {
  let cell = recurrent.gru_new(2, 1)
  let state = recurrent.gru_init_state(1)
  let inputs = [tensor.zeros([2]), tensor.zeros([3])]
  should.be_error(recurrent.gru_sequence(cell, inputs, state))
}

pub fn mha_rejects_indivisible_heads_test() {
  let mha = attention.mha_new(5, 2)
  let assert Ok(input) = tensor.matrix(1, 5, [1.0, 2.0, 3.0, 4.0, 5.0])
  should.be_error(attention.mha_forward(mha, input, input, input, option.None))
}

pub fn mha_rejects_zero_heads_test() {
  let mha = attention.mha_new(4, 0)
  let input = tensor.zeros([1, 4])
  should.be_error(attention.mha_forward(mha, input, input, input, option.None))
}

pub fn layer_norm_rejects_feature_mismatch_test() {
  let layer = normalization.layer_norm_new([2])
  let assert Ok(input) = tensor.matrix(1, 3, [1.0, 2.0, 3.0])
  should.be_error(normalization.layer_norm_forward(layer, input))
}

pub fn group_norm_rejects_channel_mismatch_test() {
  let layer = normalization.group_norm_new(2, 4)
  let assert Ok(input) = tensor.matrix(1, 5, [1.0, 2.0, 3.0, 4.0, 5.0])
  should.be_error(normalization.group_norm_forward(layer, input))
}

pub fn group_norm_rejects_indivisible_groups_test() {
  let layer = normalization.group_norm_new(2, 5)
  let assert Ok(input) = tensor.matrix(1, 5, [1.0, 2.0, 3.0, 4.0, 5.0])
  should.be_error(normalization.group_norm_forward(layer, input))
}

pub fn momentum_training_applies_l2_regularization_test() {
  let assert Ok(net) = network.new([2, 1], activation.Linear, activation.Linear)
  let input = tensor.from_list([0.5, -0.25])
  let target = tensor.from_list([1.0])
  let config =
    train.TrainConfig(
      ..train.default_config(),
      learning_rate: 0.1,
      momentum: 0.0,
      l2_lambda: 0.5,
      loss: train.MSE,
    )
  let assert Ok(#(sgd, _)) = train.train_step(net, input, target, config)
  let assert Ok(#(momentum, _, _)) =
    train.train_step_momentum(
      net,
      network.init_momentum(net),
      input,
      target,
      config,
    )
  should.equal(momentum, sgd)
}

pub fn binary_cross_entropy_rejects_shape_mismatch_test() {
  let predicted = tensor.from_list([0.5, 0.5])
  let target = tensor.from_list([1.0])
  should.be_error(train.compute_loss(
    predicted,
    target,
    train.BinaryCrossEntropy,
  ))
}

pub fn binary_cross_entropy_rejects_empty_input_test() {
  let empty = tensor.Tensor(data: [], shape: [0])
  should.be_error(train.compute_loss(empty, empty, train.BinaryCrossEntropy))
}

fn genome_with_connections(
  connections: List(neat.ConnectionGene),
) -> neat.Genome {
  neat.Genome(
    id: 1,
    nodes: [
      neat.NodeGene(0, neat.Input, neat.Linear),
      neat.NodeGene(1, neat.Bias, neat.Linear),
      neat.NodeGene(2, neat.Output, neat.Sigmoid),
    ],
    connections: connections,
    fitness: 1.0,
    adjusted_fitness: 1.0,
    species_id: 0,
  )
}

pub fn crossover_retains_unconnected_io_nodes_test() {
  let parent1 = genome_with_connections([])
  let parent2 = neat.Genome(..genome_with_connections([]), id: 2, fitness: 0.0)
  let child = neat.crossover(parent1, parent2, 42)
  should.equal(list.length(child.nodes), 3)
  should.equal(list.length(neat.forward(child, [1.0])), 1)
}

pub fn crossover_disabled_gene_can_stay_disabled_test() {
  let disabled = neat.ConnectionGene(0, 2, 0.5, False, 1)
  let enabled = neat.ConnectionGene(0, 2, 0.5, True, 1)
  let parent1 = genome_with_connections([disabled])
  let parent2 =
    neat.Genome(..genome_with_connections([enabled]), id: 2, fitness: 0.0)
  let children =
    int.range(0, 100, [], fn(acc, seed) {
      [neat.crossover(parent1, parent2, seed), ..acc]
    })
  should.be_true(
    list.any(children, fn(child) {
      case child.connections {
        [conn] -> !conn.enabled
        _ -> False
      }
    }),
  )
}

pub fn crossover_enabled_genes_stay_enabled_test() {
  let enabled = neat.ConnectionGene(0, 2, 0.5, True, 1)
  let parent1 = genome_with_connections([enabled])
  let parent2 =
    neat.Genome(..genome_with_connections([enabled]), id: 2, fitness: 0.0)
  let child = neat.crossover(parent1, parent2, 42)
  let assert [conn] = child.connections
  should.be_true(conn.enabled)
}
