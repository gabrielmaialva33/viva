# VIVA-QD API Reference

## Module Index

| Module | Description |
|--------|-------------|
| `viva/neural/neat` | NEAT neuroevolution algorithm |
| `viva/neural/holomap` | MAP-Elites with HRR encoding |
| `viva/neural/novelty` | Behavior descriptors and novelty |
| `viva/neural/neat_hybrid` | NEAT with Conv/Attention modules |
| `viva/neural/glands` | GPU-accelerated HRR operations |
| `viva/lifecycle/burn_physics` | Legacy physics batch simulation helpers |
| `viva/lifecycle/jolt` | Jolt Physics engine bindings |

---

## viva/neural/neat

### Types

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

### Functions

#### `default_config() -> NeatConfig`
Returns default NEAT configuration.

#### `xor_config() -> NeatConfig`
Returns configuration optimized for XOR problem.

#### `viva_soul_config() -> NeatConfig`
Returns configuration for VIVA soul networks (PAD -> behavior).

#### `create_population(config: NeatConfig, seed: Int) -> Population`
Creates initial population with minimal networks.

**Parameters:**
- `config`: NEAT configuration
- `seed`: Random seed for reproducibility

**Returns:** Population with `config.population_size` genomes.

#### `forward(genome: Genome, inputs: List(Float)) -> List(Float)`
Executes forward pass through the genome's neural network.

**Parameters:**
- `genome`: Network to evaluate
- `inputs`: Input values (length must match `num_inputs`)

**Returns:** Output activations (length equals `num_outputs`)

#### `mutate_weights(genome: Genome, config: NeatConfig, seed: Int) -> Genome`
Mutates connection weights.

**Parameters:**
- `genome`: Genome to mutate
- `config`: Mutation rates from config
- `seed`: Random seed

**Returns:** New genome with mutated weights.

#### `mutate_add_node(genome: Genome, population: Population, seed: Int) -> #(Genome, Population)`
Adds a new hidden node by splitting an existing connection.

**Parameters:**
- `genome`: Genome to mutate
- `population`: Population (for innovation tracking)
- `seed`: Random seed

**Returns:** Tuple of (mutated genome, updated population).

#### `mutate_add_connection(genome: Genome, population: Population, seed: Int) -> #(Genome, Population)`
Adds a new connection between unconnected nodes.

**Parameters:**
- `genome`: Genome to mutate
- `population`: Population (for innovation tracking)
- `seed`: Random seed

**Returns:** Tuple of (mutated genome, updated population).

#### `crossover(parent1: Genome, parent2: Genome, seed: Int) -> Genome`
Creates offspring from two parents using NEAT crossover.

**Note:** `parent1` should have higher or equal fitness.

**Parameters:**
- `parent1`: Fitter parent
- `parent2`: Less fit parent
- `seed`: Random seed

**Returns:** Child genome.

#### `compatibility_distance(genome1: Genome, genome2: Genome, config: NeatConfig) -> Float`
Calculates genetic distance between two genomes.

**Parameters:**
- `genome1`, `genome2`: Genomes to compare
- `config`: Coefficients for excess, disjoint, weight terms

**Returns:** Distance value (lower = more similar).

#### `speciate(population: Population, config: NeatConfig) -> Population`
Groups genomes into species based on compatibility.

**Parameters:**
- `population`: Population to speciate
- `config`: Compatibility threshold

**Returns:** Population with updated species assignments.

#### `evolve(population: Population, fitness_results: List(FitnessResult), config: NeatConfig, seed: Int) -> Population`
Evolves population to next generation.

**Parameters:**
- `population`: Current population
- `fitness_results`: Fitness for each genome
- `config`: NEAT configuration
- `seed`: Random seed

**Returns:** Next generation population.

#### `get_best(population: Population) -> Option(Genome)`
Returns the highest-fitness genome.

#### `get_stats(population: Population) -> PopulationStats`
Returns population statistics.

#### `genome_to_string(genome: Genome) -> String`
Debug string representation of genome.

---

## viva/neural/holomap

### Types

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

### Functions

#### `default_config() -> HoloMapConfig`
Returns default HoloMAP configuration (20x20 grid).

#### `fast_config() -> HoloMapConfig`
Returns fast configuration (10x10 grid).

#### `qwen3_optimized_config() -> HoloMapConfig`
Returns Qwen3-recommended configuration (5x5 grid with gradual expansion).

#### `new_grid(config: HoloMapConfig) -> MapElitesGrid`
Creates empty MAP-Elites archive.

#### `behavior_to_cell(behavior: Behavior, grid: MapElitesGrid) -> #(Int, Int)`
Maps behavior descriptor to grid cell coordinates.

#### `try_add_elite(grid: MapElitesGrid, genome_id: Int, behavior: Behavior, hrr_vector: List(Float), fitness: Float, generation: Int) -> #(MapElitesGrid, Bool)`
Attempts to add elite to grid (cell-wise elitism).

**Returns:** Tuple of (updated grid, whether added).

#### `get_elites(grid: MapElitesGrid) -> List(Elite)`
Returns all elites in the archive.

#### `coverage(grid: MapElitesGrid) -> Float`
Returns percentage of cells occupied (0-100).

#### `qd_score(grid: MapElitesGrid) -> Float`
Returns sum of all elite fitnesses.

#### `adaptive_novelty_weight(generation: Int, config: HoloMapConfig) -> Float`
Calculates novelty weight with sigmoid decay.

#### `tournament_select(grid: MapElitesGrid, tournament_size: Int, seed: Int) -> Option(Elite)`
Selects elite via tournament selection.

#### `hrr_to_behavior(hrr_vector: List(Float), dims: Int) -> Behavior`
Extracts behavior descriptor from HRR vector.

#### `hrr_to_2d_behavior(hrr_vector: List(Float)) -> Behavior`
Extracts 2D behavior (first 2 HRR dimensions).

#### `normalize_hrr(vector: List(Float)) -> List(Float)`
L2-normalizes HRR vector.

#### `normalize_grid_hrr(grid: MapElitesGrid) -> MapElitesGrid`
Normalizes all HRR vectors in grid (call every 10 generations).

#### `holographic_crossover(parent1: Elite, parent2: Elite, blend_ratio: Float) -> List(Float)`
Blends two HRR vectors with given ratio.

#### `compute_stats(grid: MapElitesGrid, generation: Int, config: HoloMapConfig) -> HoloMapStats`
Computes archive statistics.

---

## viva/neural/glands

### Types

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

### Functions

#### `default_config() -> GlandsConfig`
Returns default configuration (4096 LLM dim, 8192 HRR dim).

#### `qwen_config() -> GlandsConfig`
Returns configuration for Qwen 2.5 14B (5120 dim).

#### `small_config() -> GlandsConfig`
Returns configuration for small models (2048 dim).

#### `neat_config() -> GlandsConfig`
Returns configuration for NEAT networks (64 dim).

#### `init(config: GlandsConfig) -> Result(GlandsHandle, String)`
Initializes Glands system (creates GPU context).

**Returns:** Handle for subsequent operations or error message.

#### `project(handle: GlandsHandle, embedding: List(Float)) -> Result(List(Float), String)`
Projects embedding into HRR space.

**Parameters:**
- `handle`: Glands handle
- `embedding`: Input vector (length must match `llm_dim`)

**Returns:** HRR vector (length equals `hrr_dim`).

#### `bind(handle: GlandsHandle, a: List(Float), b: List(Float)) -> Result(List(Float), String)`
Binds two HRR vectors via circular convolution (GPU-accelerated).

**Parameters:**
- `handle`: Glands handle
- `a`, `b`: HRR vectors (must have length `hrr_dim`)

**Returns:** Bound vector.

#### `unbind(handle: GlandsHandle, trace: List(Float), key: List(Float)) -> Result(List(Float), String)`
Unbinds (retrieves) from HRR trace via circular correlation.

**Parameters:**
- `handle`: Glands handle
- `trace`: Holographic trace
- `key`: Key to unbind with

**Returns:** Retrieved vector (approximate).

#### `similarity(a: List(Float), b: List(Float)) -> Result(Float, String)`
Computes cosine similarity (SIMD-accelerated).

**Returns:** Value in [-1, 1].

#### `batch_similarity(vectors: List(List(Float)), query: List(Float)) -> Result(List(Float), String)`
Computes similarities of multiple vectors against query (parallel).

#### `superpose(vectors: List(List(Float))) -> Result(List(Float), String)`
Superimposes (adds and normalizes) multiple vectors.

#### `check() -> String`
Returns system status string.

**Example:** `"GLANDS_ULTRA_OK (SIMD: AVX2, GPU: CUDA, Threads: 16)"`

#### `benchmark(handle: GlandsHandle, iterations: Int) -> String`
Runs benchmark and returns timing report.

---

## Legacy domain modules removed

The domain-specific training modules from a previous iteration were removed from the active codebase.

---

## viva/lifecycle/jolt

Rigid body simulation on the CPU. It needs the optional `viva_jolt` NIF; `native/viva_jolt/README.md` explains how to
build it.

A `World` is mutable: functions change it in place and do not return a new one. Functions that take a `BodyId` return
`False` or `Error(Nil)` when the world has no such body.

### Types

#### `World`
Opaque type for a Jolt physics world.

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

`Static` bodies never move, `Kinematic` bodies move only by code and ignore forces, and `Dynamic` bodies are fully
simulated.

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

`normal` is the direction that moves `body2` out of the collision. `contact_point` is the base offset of Jolt's contact
manifold, not an exact point on either surface. In `ContactRemoved` events, `normal`, `penetration_depth` and
`contact_point` are zero.

### Vectors and quaternions

#### `vec3(x: Float, y: Float, z: Float) -> Vec3`
Creates a vector.

#### `vec3_zero() -> Vec3`
Returns the zero vector.

#### `vec3_up()`, `vec3_down()`, `vec3_forward()`, `vec3_back()`, `vec3_right()`, `vec3_left()`
Return the unit vectors +Y, -Y, +Z, -Z, +X and -X. Each takes no arguments and returns a `Vec3`.

#### `quat(x: Float, y: Float, z: Float, w: Float) -> Quat`
Creates a quaternion.

#### `quat_identity() -> Quat`
Returns the identity quaternion (no rotation).

### World

#### `world_new() -> World`
Creates an empty world with Jolt's default gravity, 9.81 m/s² along -Y.

#### `step(world: World, dt: Float) -> Int`
Advances the simulation by `dt` seconds and returns the total number of steps taken.

#### `step_n(world: World, n: Int, dt: Float) -> Int`
Advances the simulation by `n` steps of `dt` seconds each and returns the total number of steps taken.

#### `optimize(world: World) -> Nil`
Optimizes the broad phase. Call it after adding the static bodies.

#### `body_count(world: World) -> Int`
Returns the number of bodies.

#### `get_tick(world: World) -> Int`
Returns the total number of steps taken.

#### `check() -> String`
Returns the version string of the NIF.

### Body creation

New bodies have density 1000 kg/m³, friction 0.5 and restitution 0.5; mass follows from the shape. If Jolt rejects the
shape, such as a sphere with negative radius, no body is added and the returned `BodyId` matches none.

#### `create_box(world: World, position: Vec3, half_extents: Vec3, motion_type: MotionType) -> BodyId`
Adds a box. `half_extents` is half its size on each axis.

#### `create_sphere(world: World, position: Vec3, radius: Float, motion_type: MotionType) -> BodyId`
Adds a sphere.

#### `create_capsule(world: World, position: Vec3, half_height: Float, radius: Float, motion_type: MotionType) -> BodyId`
Adds a capsule. `half_height` is half the height of its cylindrical part, without the caps.

#### `create_cylinder(world: World, position: Vec3, half_height: Float, radius: Float, motion_type: MotionType) -> BodyId`
Adds a cylinder.

### Body state

#### `get_state(world: World, body: BodyId) -> Result(BodyState, Nil)`
Gets position, velocities, rotation and activity in one value.

#### `get_position(world: World, body: BodyId) -> Result(Vec3, Nil)`
Gets the position.

#### `set_position(world: World, body: BodyId, position: Vec3) -> Bool`
Teleports the body.

#### `get_rotation(world: World, body: BodyId) -> Result(Quat, Nil)`
Gets the rotation.

#### `set_rotation(world: World, body: BodyId, rotation: Quat) -> Bool`
Sets the rotation.

#### `get_velocity(world: World, body: BodyId) -> Result(Vec3, Nil)`
Gets the linear velocity.

#### `set_velocity(world: World, body: BodyId, velocity: Vec3) -> Bool`
Sets the linear velocity.

#### `get_angular_velocity(world: World, body: BodyId) -> Result(Vec3, Nil)`
Gets the angular velocity.

#### `set_angular_velocity(world: World, body: BodyId, velocity: Vec3) -> Bool`
Sets the angular velocity.

#### `is_active(world: World, body: BodyId) -> Bool`
Tells whether the body is awake. Jolt puts resting bodies to sleep.

#### `activate(world: World, body: BodyId) -> Bool`
Wakes the body.

#### `deactivate(world: World, body: BodyId) -> Bool`
Puts the body to sleep.

### Forces and movement

#### `add_force(world: World, body: BodyId, force: Vec3) -> Bool`
Adds a force, in N, for the next step.

#### `add_torque(world: World, body: BodyId, torque: Vec3) -> Bool`
Adds a torque, in N·m, for the next step.

#### `add_impulse(world: World, body: BodyId, impulse: Vec3) -> Bool`
Applies an impulse, in N·s.

#### `add_angular_impulse(world: World, body: BodyId, impulse: Vec3) -> Bool`
Applies an angular impulse, in N·m·s.

#### `move_kinematic(world: World, body: BodyId, target_position: Vec3, target_rotation: Quat, dt: Float) -> Bool`
Gives the body the velocity that takes it to the target in `dt` seconds. The movement happens in the next `step`.

#### `move_kinematic_to(world: World, body: BodyId, target: Vec3, dt: Float) -> Bool`
Same as `move_kinematic` with the identity quaternion as target rotation, so a rotated body turns back to it.

### Body properties

#### `get_friction(world: World, body: BodyId) -> Result(Float, Nil)`
Gets the friction coefficient.

#### `set_friction(world: World, body: BodyId, friction: Float) -> Bool`
Sets the friction coefficient.

#### `get_restitution(world: World, body: BodyId) -> Result(Float, Nil)`
Gets the restitution (bounciness).

#### `set_restitution(world: World, body: BodyId, restitution: Float) -> Bool`
Sets the restitution, from 0 (no bounce) to 1.

#### `get_gravity_factor(world: World, body: BodyId) -> Result(Float, Nil)`
Gets the gravity multiplier of the body.

#### `set_gravity_factor(world: World, body: BodyId, factor: Float) -> Bool`
Sets the gravity multiplier: 0 is weightless, 1 is normal.

### Queries

#### `cast_ray(world: World, origin: Vec3, direction: Vec3) -> RayResult`
Finds the first body along the ray. The length of `direction` is the length of the ray, and `fraction` is how far along
it the hit is, from 0 to 1. A ray that starts inside a body hits that body at 0.

#### `cast_ray_down(world: World, from: Vec3, distance: Float) -> RayResult`
Casts a ray along -Y, for ground checks.

#### `has_contacts(world: World) -> Bool`
Tells whether there are unread contact events.

#### `get_contacts(world: World) -> List(ContactEvent)`
Returns the contact events since the last call and clears them. Unread events accumulate, so call it regularly.

---

## Error Handling Patterns

### Result Types

Most functions return `Result(T, String)` for error handling:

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

### Lookups

Jolt body lookups return `Result(T, Nil)`. The only failure is a `BodyId` that the world does not have, so there is no
message:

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

`neat.get_best` and `holomap.tournament_select` return `Option` instead.
