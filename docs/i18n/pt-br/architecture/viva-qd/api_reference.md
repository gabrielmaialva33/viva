# Referência da API do VIVA-QD

## Índice de módulos

| Módulo | Descrição |
|--------|-------------|
| `viva/neural/neat` | Algoritmo de neuroevolução NEAT |
| `viva/neural/holomap` | MAP-Elites com codificação por HRR |
| `viva/neural/novelty` | Descritores de comportamento e novidade |
| `viva/neural/neat_hybrid` | NEAT com módulos de convolução e atenção |
| `viva/neural/glands` | Operações de HRR aceleradas por GPU |
| `viva/lifecycle/burn_physics` | Funções auxiliares da versão antiga para simulações de física em lote |
| `viva/lifecycle/jolt` | Interface com o motor de física Jolt Physics |

---

## viva/neural/neat

### Tipos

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

### Funções

#### `default_config() -> NeatConfig`
Retorna a configuração padrão do NEAT.

#### `xor_config() -> NeatConfig`
Retorna a configuração otimizada para o problema do XOR.

#### `viva_soul_config() -> NeatConfig`
Retorna a configuração das redes da alma da VIVA (PAD -> comportamento).

#### `create_population(config: NeatConfig, seed: Int) -> Population`
Cria a população inicial com redes mínimas.

**Parâmetros:**
- `config`: configuração do NEAT
- `seed`: seed do gerador aleatório para reproduzir os resultados

**Retorno:** população com `config.population_size` genomas.

#### `forward(genome: Genome, inputs: List(Float)) -> List(Float)`
Faz a propagação direta na rede neural do genoma.

**Parâmetros:**
- `genome`: rede a avaliar
- `inputs`: valores de entrada (a lista deve ter `num_inputs` elementos)

**Retorno:** ativações de saída (lista de `num_outputs` elementos)

#### `mutate_weights(genome: Genome, config: NeatConfig, seed: Int) -> Genome`
Aplica mutações aos pesos das conexões.

**Parâmetros:**
- `genome`: genoma que vai sofrer a mutação
- `config`: taxas de mutação definidas na configuração
- `seed`: seed do gerador aleatório

**Retorno:** novo genoma com os pesos alterados pela mutação.

#### `mutate_add_node(genome: Genome, population: Population, seed: Int) -> #(Genome, Population)`
Divide uma conexão existente para inserir um novo nó oculto.

**Parâmetros:**
- `genome`: genoma que vai sofrer a mutação
- `population`: população (para acompanhar as inovações)
- `seed`: seed do gerador aleatório

**Retorno:** tupla (genoma após a mutação, população atualizada).

#### `mutate_add_connection(genome: Genome, population: Population, seed: Int) -> #(Genome, Population)`
Cria uma conexão entre dois nós que não estavam ligados.

**Parâmetros:**
- `genome`: genoma que vai sofrer a mutação
- `population`: população (para acompanhar as inovações)
- `seed`: seed do gerador aleatório

**Retorno:** tupla (genoma após a mutação, população atualizada).

#### `crossover(parent1: Genome, parent2: Genome, seed: Int) -> Genome`
Gera um descendente a partir de dois pais com o cruzamento do NEAT.

**Nota:** o fitness de `parent1` deve ser maior ou igual ao do outro pai.

**Parâmetros:**
- `parent1`: pai com maior fitness
- `parent2`: pai com menor fitness
- `seed`: seed do gerador aleatório

**Retorno:** genoma do descendente.

#### `compatibility_distance(genome1: Genome, genome2: Genome, config: NeatConfig) -> Float`
Calcula a distância genética entre dois genomas.

**Parâmetros:**
- `genome1`, `genome2`: genomas a comparar
- `config`: coeficientes dos termos de genes em excesso, genes disjuntos e pesos

**Retorno:** valor da distância (quanto menor, mais semelhantes são os genomas).

#### `speciate(population: Population, config: NeatConfig) -> Population`
Agrupa os genomas em espécies com base na compatibilidade.

**Parâmetros:**
- `population`: população a dividir em espécies
- `config`: limiar de compatibilidade

**Retorno:** população com a espécie de cada genoma atualizada.

#### `evolve(population: Population, fitness_results: List(FitnessResult), config: NeatConfig, seed: Int) -> Population`
Faz a população evoluir para a próxima geração.

**Parâmetros:**
- `population`: população atual
- `fitness_results`: fitness de cada genoma
- `config`: configuração do NEAT
- `seed`: seed do gerador aleatório

**Retorno:** população da próxima geração.

#### `get_best(population: Population) -> Option(Genome)`
Retorna o genoma de maior fitness.

#### `get_stats(population: Population) -> PopulationStats`
Retorna as estatísticas da população.

#### `genome_to_string(genome: Genome) -> String`
Representa o genoma como texto para depuração.

---

## viva/neural/holomap

### Tipos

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

### Funções

#### `default_config() -> HoloMapConfig`
Retorna a configuração padrão do HoloMAP (grade 20x20).

#### `fast_config() -> HoloMapConfig`
Retorna a configuração rápida (grade 10x10).

#### `qwen3_optimized_config() -> HoloMapConfig`
Retorna a configuração recomendada pelo Qwen3 (grade 5x5 com expansão gradual).

#### `new_grid(config: HoloMapConfig) -> MapElitesGrid`
Cria um arquivo vazio do MAP-Elites.

#### `behavior_to_cell(behavior: Behavior, grid: MapElitesGrid) -> #(Int, Int)`
Mapeia um descritor de comportamento para as coordenadas de uma célula da grade.

#### `try_add_elite(grid: MapElitesGrid, genome_id: Int, behavior: Behavior, hrr_vector: List(Float), fitness: Float, generation: Int) -> #(MapElitesGrid, Bool)`
Tenta inserir uma elite na grade (elitismo por célula).

**Retorno:** tupla (grade atualizada, indicação de que a elite foi inserida ou não).

#### `get_elites(grid: MapElitesGrid) -> List(Elite)`
Retorna todas as elites do arquivo.

#### `coverage(grid: MapElitesGrid) -> Float`
Retorna a porcentagem de células ocupadas (0-100).

#### `qd_score(grid: MapElitesGrid) -> Float`
Retorna a soma dos valores de fitness de todas as elites.

#### `adaptive_novelty_weight(generation: Int, config: HoloMapConfig) -> Float`
Calcula o peso da novidade com decaimento sigmoide.

#### `tournament_select(grid: MapElitesGrid, tournament_size: Int, seed: Int) -> Option(Elite)`
Seleciona uma elite por torneio.

#### `hrr_to_behavior(hrr_vector: List(Float), dims: Int) -> Behavior`
Extrai um descritor de comportamento do vetor HRR.

#### `hrr_to_2d_behavior(hrr_vector: List(Float)) -> Behavior`
Extrai o comportamento em 2D (as primeiras 2 dimensões da HRR).

#### `normalize_hrr(vector: List(Float)) -> List(Float)`
Normaliza o vetor HRR pela norma L2.

#### `normalize_grid_hrr(grid: MapElitesGrid) -> MapElitesGrid`
Normaliza todos os vetores HRR da grade (chame a função a cada 10 gerações).

#### `holographic_crossover(parent1: Elite, parent2: Elite, blend_ratio: Float) -> List(Float)`
Combina dois vetores HRR na proporção indicada.

#### `compute_stats(grid: MapElitesGrid, generation: Int, config: HoloMapConfig) -> HoloMapStats`
Calcula as estatísticas do arquivo.

---

## viva/neural/glands

### Tipos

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

### Funções

#### `default_config() -> GlandsConfig`
Retorna a configuração padrão (4096 dimensões no LLM, 8192 na HRR).

#### `qwen_config() -> GlandsConfig`
Retorna a configuração do Qwen 2.5 14B (5120 dimensões).

#### `small_config() -> GlandsConfig`
Retorna a configuração para modelos pequenos (2048 dimensões).

#### `neat_config() -> GlandsConfig`
Retorna a configuração para redes NEAT (64 dimensões).

#### `init(config: GlandsConfig) -> Result(GlandsHandle, String)`
Inicializa o sistema Glands (cria o contexto da GPU).

**Retorno:** handle para as próximas operações ou mensagem de erro.

#### `project(handle: GlandsHandle, embedding: List(Float)) -> Result(List(Float), String)`
Projeta o embedding no espaço de HRR.

**Parâmetros:**
- `handle`: handle do Glands
- `embedding`: vetor de entrada (deve ter `llm_dim` elementos)

**Retorno:** vetor HRR com `hrr_dim` elementos.

#### `bind(handle: GlandsHandle, a: List(Float), b: List(Float)) -> Result(List(Float), String)`
Associa dois vetores HRR por convolução circular com aceleração por GPU.

**Parâmetros:**
- `handle`: handle do Glands
- `a`, `b`: vetores HRR (cada um deve ter `hrr_dim` elementos)

**Retorno:** vetor resultante da associação.

#### `unbind(handle: GlandsHandle, trace: List(Float), key: List(Float)) -> Result(List(Float), String)`
Dissocia e recupera um vetor de um traço de HRR por correlação circular.

**Parâmetros:**
- `handle`: handle do Glands
- `trace`: traço holográfico
- `key`: chave para a dissociação

**Retorno:** vetor recuperado (aproximado).

#### `similarity(a: List(Float), b: List(Float)) -> Result(Float, String)`
Calcula a similaridade de cosseno com aceleração por SIMD.

**Retorno:** valor no intervalo [-1, 1].

#### `batch_similarity(vectors: List(List(Float)), query: List(Float)) -> Result(List(Float), String)`
Calcula em paralelo a similaridade de vários vetores com o vetor de consulta.

#### `superpose(vectors: List(List(Float))) -> Result(List(Float), String)`
Sobrepõe vários vetores (soma e normaliza).

#### `check() -> String`
Retorna uma string com o estado do sistema.

**Exemplo:** `"GLANDS_ULTRA_OK (SIMD: AVX2, GPU: CUDA, Threads: 16)"`

#### `benchmark(handle: GlandsHandle, iterations: Int) -> String`
Roda o benchmark e retorna um relatório com os tempos medidos.

---

## Remoção dos antigos módulos de domínio

Os módulos de treino específicos de cada domínio de uma versão anterior foram removidos do código atual.

---

## viva/lifecycle/jolt

Simulação de corpos rígidos na CPU. Precisa da NIF opcional `viva_jolt`. O arquivo `native/viva_jolt/README.md` explica como
compilá-la.

Um `World` é mutável: as funções alteram o próprio mundo em vez de retornar um novo. As funções que recebem um `BodyId`
retornam `False` ou `Error(Nil)` quando o corpo não existe naquele mundo.

### Tipos

#### `World`
Tipo opaco que representa um mundo de simulação física do Jolt.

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

Corpos `Static` nunca se movem. Corpos `Kinematic` só se movem por ação do código e ignoram as forças. O Jolt simula
por completo os corpos `Dynamic`.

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

`normal` é a direção em que se deve mover `body2` para tirá-lo da colisão. `contact_point` é o deslocamento de base do
conjunto de contatos do Jolt, não um ponto exato em nenhuma das superfícies. Nos eventos `ContactRemoved`, `normal`,
`penetration_depth` e `contact_point` valem zero.

### Vetores e quatérnios

#### `vec3(x: Float, y: Float, z: Float) -> Vec3`
Cria um vetor.

#### `vec3_zero() -> Vec3`
Retorna o vetor nulo.

#### `vec3_up()`, `vec3_down()`, `vec3_forward()`, `vec3_back()`, `vec3_right()`, `vec3_left()`
Retornam os vetores unitários +Y, -Y, +Z, -Z, +X e -X. Todas são chamadas sem argumentos e cada uma retorna um `Vec3`.

#### `quat(x: Float, y: Float, z: Float, w: Float) -> Quat`
Cria um quatérnio.

#### `quat_identity() -> Quat`
Retorna o quatérnio identidade (sem rotação).

### Mundo

#### `world_new() -> World`
Cria um mundo vazio com a gravidade padrão do Jolt, 9.81 m/s² na direção -Y.

#### `step(world: World, dt: Float) -> Int`
Avança a simulação em `dt` segundos e retorna o total de passos já executados.

#### `step_n(world: World, n: Int, dt: Float) -> Int`
Avança a simulação em `n` passos de `dt` segundos cada e retorna o total de passos já executados.

#### `optimize(world: World) -> Nil`
Otimiza a fase ampla de detecção de colisões. Chame a função depois de adicionar os corpos estáticos.

#### `body_count(world: World) -> Int`
Retorna o número de corpos.

#### `get_tick(world: World) -> Int`
Retorna o total de passos já executados.

#### `check() -> String`
Retorna a versão da NIF como uma string.

### Criação de corpos

Os corpos novos têm densidade de 1000 kg/m³, atrito de 0.5 e restituição de 0.5. A massa depende da forma. Se o Jolt
rejeitar a forma, como no caso de uma esfera com raio negativo, nenhum corpo é adicionado e o `BodyId` retornado não
corresponde a corpo algum.

#### `create_box(world: World, position: Vec3, half_extents: Vec3, motion_type: MotionType) -> BodyId`
Adiciona uma caixa. `half_extents` indica a metade do tamanho da caixa em cada eixo.

#### `create_sphere(world: World, position: Vec3, radius: Float, motion_type: MotionType) -> BodyId`
Adiciona uma esfera.

#### `create_capsule(world: World, position: Vec3, half_height: Float, radius: Float, motion_type: MotionType) -> BodyId`
Adiciona uma cápsula. `half_height` é a metade da altura da parte cilíndrica, sem as calotas.

#### `create_cylinder(world: World, position: Vec3, half_height: Float, radius: Float, motion_type: MotionType) -> BodyId`
Adiciona um cilindro.

### Estado do corpo

#### `get_state(world: World, body: BodyId) -> Result(BodyState, Nil)`
Retorna a posição, as velocidades, a rotação e o estado de atividade em um único valor.

#### `get_position(world: World, body: BodyId) -> Result(Vec3, Nil)`
Retorna a posição.

#### `set_position(world: World, body: BodyId, position: Vec3) -> Bool`
Teletransporta o corpo.

#### `get_rotation(world: World, body: BodyId) -> Result(Quat, Nil)`
Retorna a rotação.

#### `set_rotation(world: World, body: BodyId, rotation: Quat) -> Bool`
Define a rotação.

#### `get_velocity(world: World, body: BodyId) -> Result(Vec3, Nil)`
Retorna a velocidade linear.

#### `set_velocity(world: World, body: BodyId, velocity: Vec3) -> Bool`
Define a velocidade linear.

#### `get_angular_velocity(world: World, body: BodyId) -> Result(Vec3, Nil)`
Retorna a velocidade angular.

#### `set_angular_velocity(world: World, body: BodyId, velocity: Vec3) -> Bool`
Define a velocidade angular.

#### `is_active(world: World, body: BodyId) -> Bool`
Indica se o corpo está acordado. O Jolt põe os corpos em repouso para dormir.

#### `activate(world: World, body: BodyId) -> Bool`
Acorda o corpo.

#### `deactivate(world: World, body: BodyId) -> Bool`
Põe o corpo para dormir.

### Forças e movimento

#### `add_force(world: World, body: BodyId, force: Vec3) -> Bool`
Adiciona uma força, em N, para o próximo passo.

#### `add_torque(world: World, body: BodyId, torque: Vec3) -> Bool`
Adiciona um torque, em N·m, para o próximo passo.

#### `add_impulse(world: World, body: BodyId, impulse: Vec3) -> Bool`
Aplica um impulso, em N·s.

#### `add_angular_impulse(world: World, body: BodyId, impulse: Vec3) -> Bool`
Aplica um impulso angular, em N·m·s.

#### `move_kinematic(world: World, body: BodyId, target_position: Vec3, target_rotation: Quat, dt: Float) -> Bool`
Dá ao corpo a velocidade necessária para chegar ao alvo em `dt` segundos. O movimento acontece no próximo `step`.

#### `move_kinematic_to(world: World, body: BodyId, target: Vec3, dt: Float) -> Bool`
Faz o mesmo que `move_kinematic`, mas usa o quatérnio identidade como rotação de destino. Assim, um corpo que estava girado volta à orientação do quatérnio identidade.

### Propriedades do corpo

#### `get_friction(world: World, body: BodyId) -> Result(Float, Nil)`
Retorna o coeficiente de atrito.

#### `set_friction(world: World, body: BodyId, friction: Float) -> Bool`
Define o coeficiente de atrito.

#### `get_restitution(world: World, body: BodyId) -> Result(Float, Nil)`
Retorna o coeficiente de restituição (o quanto o corpo quica).

#### `set_restitution(world: World, body: BodyId, restitution: Float) -> Bool`
Define o coeficiente de restituição, de 0 (não quica) a 1.

#### `get_gravity_factor(world: World, body: BodyId) -> Result(Float, Nil)`
Retorna o multiplicador de gravidade do corpo.

#### `set_gravity_factor(world: World, body: BodyId, factor: Float) -> Bool`
Define o multiplicador de gravidade: 0 deixa o corpo sem peso e 1 corresponde à gravidade normal.

### Consultas

#### `cast_ray(world: World, origin: Vec3, direction: Vec3) -> RayResult`
Encontra o primeiro corpo no caminho do raio. O comprimento de `direction` é o do raio, e `fraction` indica a fração
desse comprimento até o ponto atingido, de 0 a 1. Se o raio parte de dentro de um corpo, atinge esse corpo em 0.

#### `cast_ray_down(world: World, from: Vec3, distance: Float) -> RayResult`
Lança um raio na direção -Y para verificar se há chão.

#### `has_contacts(world: World) -> Bool`
Indica se há eventos de contato ainda não lidos.

#### `get_contacts(world: World) -> List(ContactEvent)`
Retorna os eventos de contato desde a última chamada e os apaga. Os eventos não lidos se acumulam, então chame a função com frequência.

---

## Padrões de tratamento de erros

### Tipos Result

A maioria das funções retorna `Result(T, String)` para o tratamento de erros:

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

### Consultas a corpos

As consultas a corpos no Jolt retornam `Result(T, Nil)`. O único caso de falha é o de um `BodyId` que não existe no
mundo, por isso não há mensagem:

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

Já `neat.get_best` e `holomap.tournament_select` retornam `Option`.
