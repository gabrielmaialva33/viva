# Arquitetura técnica do VIVA-QD

## Visão geral

O VIVA-QD implementa um sistema heterogêneo de neuroevolução em quatro camadas: Gleam (aplicação), Erlang/OTP (supervisão), Rust (ponte com o código nativo) e CUDA (processamento).

## Diagrama do sistema

```
+============================================================================+
|                            ARQUITETURA DO VIVA-QD                          |
+============================================================================+

    +------------------------------------------------------------------+
    |                        APLICAÇÃO EM GLEAM                        |
    |------------------------------------------------------------------|
    | viva/neural/neat.gleam     | Genoma NEAT, mutações, cruzamento   |
    | viva/neural/holomap.gleam  | Grade MAP-Elites, mapeamento de     |
    |                            | comportamentos                      |
    | viva/neural/novelty.gleam  | Descritores de comportamento e      |
    |                            | cálculo da novidade                 |
    | [legado] módulos de treino | Módulos de treino por domínio       |
    | por domínio removidos      | removidos                           |
    +------------------------------------------------------------------+
                                    |
                                    | FFI do Gleam (@external)
                                    v
    +------------------------------------------------------------------+
    |                   AMBIENTE DE EXECUÇÃO ERLANG/OTP                |
    |------------------------------------------------------------------|
    | viva/supervisor.gleam      | Árvore de supervisão do OTP         |
    | gleam_otp                  | Gestão de processos, gen_server     |
    | BEAM VM                    | Escalonador, coleta de lixo         |
    +------------------------------------------------------------------+
                                    |
                                    | NIF via Rustler
                                    v
    +------------------------------------------------------------------+
    |                        CAMADA NATIVA EM RUST                     |
    |------------------------------------------------------------------|
    | native/viva_glands/        | Operações de HRR, projeções         |
    |   - glands_init()          | Inicializa o contexto da GPU        |
    |   - glands_bind()          | Convolução circular (cuFFT)         |
    |   - glands_project()       | Projeção LLM -> HRR (Candle)        |
    |   - glands_similarity()    | Similaridade de cosseno com SIMD    |
    +------------------------------------------------------------------+
                                    |
                                    | API do driver CUDA
                                    v
    +------------------------------------------------------------------+
    |                         PROCESSAMENTO EM CUDA                    |
    |------------------------------------------------------------------|
    | cuFFT                      | FFT para convolução circular        |
    | Candle CUDA                | Operações com tensores, matmul      |
    | burn-rs                    | Propagação direta em lote nas redes |
    | Kernels próprios           | Multiplicação de números complexos  |
    +------------------------------------------------------------------+
```

## Detalhes dos componentes

### 1. Camada de aplicação em Gleam

#### 1.1 Implementação do NEAT (`viva/neural/neat.gleam`)

Tipos principais:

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

Funções principais:

| Função | O que faz |
|----------|---------|
| `create_population(config, seed)` | Inicializa redes mínimas |
| `forward(genome, inputs)` | Faz a propagação direta em ordem topológica |
| `mutate_weights(genome, config, seed)` | Perturba ou reinicializa os pesos |
| `mutate_add_node(genome, pop, seed)` | Divide uma conexão |
| `mutate_add_connection(genome, pop, seed)` | Acrescenta uma sinapse |
| `crossover(parent1, parent2, seed)` | Alinha os genes pelo número de inovação |
| `speciate(population, config)` | Agrupa genomas semelhantes |
| `evolve(population, results, config, seed)` | Avança uma geração completa |

#### 1.2 HoloMAP-Elites (`viva/neural/holomap.gleam`)

Tipos principais:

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

Funções principais:

| Função | O que faz |
|----------|---------|
| `new_grid(config)` | Cria um arquivo vazio |
| `behavior_to_cell(behavior, grid)` | Mapeia o comportamento para uma célula da grade |
| `try_add_elite(grid, ...)` | Atualiza a grade com elitismo por célula |
| `get_elites(grid)` | Recupera todas as elites |
| `coverage(grid)` | Calcula a porcentagem de células ocupadas |
| `qd_score(grid)` | Soma os valores de fitness das elites |
| `adaptive_novelty_weight(gen, config)` | Aplica um decaimento sigmoide |
| `tournament_select(grid, size, seed)` | Seleciona uma elite do arquivo |

#### 1.3 Módulos de treino por domínio (legado)

Os antigos módulos de treino foram removidos do código. Hoje, o que restou da lógica de treino é exercitado pelos módulos centrais de neuroevolução (`neat`, `holomap`, `novelty`) e pelas simulações de física que usam NIFs.

O repositório atual não contém nenhum módulo específico dos domínios antigos.

### 2. Camada Erlang/OTP

#### 2.1 Árvore de supervisão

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
    |       +-- glands_manager (recurso da GPU)
    |
    +-- telemetry_supervisor (rest_for_one)
            |
            +-- metrics_collector
            +-- metrics_reporter
```

#### 2.2 Comunicação entre processos

```
                    +-----------------+
                    |   Treinador     |
                    |  (orquestrador) |
                    +-----------------+
                           |
        +------------------+------------------+
        |                  |                  |
        v                  v                  v
+---------------+  +---------------+  +---------------+
| Processo 1    |  | Processo 2    |  | Processo N    |
| avalia genoma |  | avalia genoma |  | avalia genoma |
+---------------+  +---------------+  +---------------+
        |                  |                  |
        +------------------+------------------+
                           |
                           v
                  +------------------+
                  | Gestor de Glands |
                  | (recurso da GPU) |
                  +------------------+
```

### 3. Camada nativa em Rust

#### 3.1 Interface das NIFs (`native/viva_glands/src/lib.rs`)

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

#### 3.2 Alternativa em CPU (SIMD)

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

### 4. Camada de processamento em CUDA

#### 4.1 Operações de HRR com a cuFFT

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

#### 4.2 Kernel CUDA próprio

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

#### 4.3 Projeção com o Candle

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

## Fluxo de dados

### Fluxo de dados na propagação direta

```
Gleam                    Erlang                   Rust                     CUDA
  |                        |                        |                        |
  | genome                 |                        |                        |
  +----------------------->|                        |                        |
  |                        | chamada à NIF          |                        |
  |                        +----------------------->|                        |
  |                        |                        | weights[]              |
  |                        |                        +----------------------->|
  |                        |                        |                        |
  |                        |                        | propagação na GPU      |
  |                        |                        |<-----------------------+
  |                        |                        |                        |
  |                        | outputs[]              |                        |
  |                        |<-----------------------+                        |
  |  outputs[]             |                        |                        |
  |<-----------------------+                        |                        |
  |                        |                        |                        |
```

### Organização da memória

```
Heap da BEAM           Pilha/heap do Rust        Memória da GPU
+-------------+        +---------------+         +------------------+
| Genome      |        | Vec<f32>      |         | d_weights        |
| (Gleam)     |  --->  | weights       |  --->   | (formato cuBLAS) |
+-------------+        +---------------+         +------------------+
                              |
                       Sem cópia sempre que possível
                       (padrão resource_arc)
```

## Características de desempenho

### Latência por operação

Estes números são estimativas. O repositório não tem log de medição para eles.

| Operação | Tempo (us) | Observações |
|-----------|-----------|-------|
| Gleam -> FFI do Erlang | 0.1 | Desprezível |
| Erlang -> NIF em Rust | 2.0 | Conversão de lista |
| Rust -> CUDA H2D | 15.0 | Para 8192 floats |
| cuFFT direta | 8.0 | C2C de 8192 pontos |
| Multiplicação de números complexos | 1.2 | Kernel próprio |
| cuFFT inversa | 8.0 | C2C de 8192 pontos |
| CUDA -> Rust D2H | 12.0 | Para 8192 floats |
| Rust -> Erlang | 3.0 | Vec -> List |
| **Total da associação de vetores HRR** | **~50** | Uma operação |

### Como aumentar a taxa de processamento

1. **Processamento em lote**: diluir o custo da transferência entre várias operações
2. **Streams assíncronos**: sobrepor H2D, processamento e D2H
3. **Pool de recursos**: reutilizar os handles da GPU entre chamadas às NIFs
4. **Dirty schedulers**: evitar o bloqueio dos escalonadores da BEAM

### Uso de memória

| Componente | Tamanho | Observações |
|-----------|------|-------|
| Buffer de HRR (por handle) | 3 x 8192 x 8 bytes = 192KB | Números complexos em ponto flutuante |
| Matriz de projeção | 4096 x 8192 x 4 bytes = 128MB | FP32 |
| Plano da cuFFT | ~1MB | Em cache |
| Contexto CUDA | ~300MB | Por processo |
| **Total por instância de Glands** | **~430MB** | VRAM da GPU |

## Tratamento de erros

### Camada Gleam

```gleam
case glands.bind(handle, a, b) {
  Ok(result) -> process_result(result)
  Error(msg) -> {
    telemetry.log_error("glands_bind_failed", msg)
    fallback_cpu_bind(a, b)
  }
}
```

### Camada Rust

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

### Supervisão do OTP

```
Estratégia de supervisão: one_for_one

Falha de um processo filho -> Reiniciar apenas esse filho
Limite de reinícios: 10 a cada 60 segundos
Ao ultrapassar o limite: encaminhar a falha ao supervisor pai
```

## Referência de configuração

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

## Visualizador da simulação da VIVA (legado, removido)

Esta seção documentava um visualizador antigo feito com Bevy (`bevy_simulator`) para um cliente de simulação que foi removido. O código desse cliente já não faz parte do repositório.

### 1. Protocolo de mensagens via WebSocket

A comunicação usa mensagens serializadas em JSON. Está previsto o uso de MessagePack para reduzir o custo da transmissão pela rede.

#### **Mensagens para o cliente (Gleam -> Bevy)**

São comandos ou atualizações de estado que o servidor em Gleam envia ao cliente em Bevy.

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

#### **Mensagens para o servidor (Bevy -> Gleam)**

São eventos ou resultados que o cliente em Bevy envia ao servidor em Gleam.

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

### 2. Estrutura do projeto em Bevy

O projeto segue a estrutura padrão de uma aplicação em Bevy.

**Dependências do `Cargo.toml`:**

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

**Estrutura de pastas:**

```
bevy_simulator/
├── Cargo.toml
└── src/
    ├── main.rs         # Ponto de entrada da aplicação, plugins do Bevy
    ├── components.rs   # Componentes próprios (por exemplo, Ball e Cue)
    ├── resources.rs    # Recursos globais (por exemplo, conexão WebSocket)
    ├── systems/        # Sistemas de lógica do jogo
    │   ├── setup.rs
    │   ├── network.rs
    │   ├── physics.rs
    │   └── rendering.rs
    └── plugins/        # Plugins próprios do Bevy para organizar o código
```

### 3. Detalhes da renderização das bolas

Para dar às bolas de sinuca uma aparência fotorrealista em hardware de alto desempenho como a RTX 4090, o visualizador combina texturas procedurais e materiais PBR avançados.

**Texturas procedurais das bolas:**

Um sistema gera as texturas das bolas na inicialização. Como um renderizador completo de fontes é complexo, uma forma mais simples é desenhar os sprites dos números, já renderizados, sobre um fundo circular colorido.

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

**Configuração do material PBR:**

O segredo para dar realismo à esfera da simulação está nas propriedades de verniz do `StandardMaterial`, que simulam uma camada polida e refletora sobre o material de base.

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

**Ambiente e sombras:**

- **Reflexos:** o visualizador carrega um mapa de ambiente HDRI e o define como `EnvironmentMapLight` para gerar reflexos realistas nas bolas a partir da imagem.
- **Sombras:** a `DirectionalLight` principal usa sombras de alta qualidade para dar a impressão de que os objetos estão apoiados na superfície.

### 4. Física da rotação no bevy_xpbd

O `bevy_xpbd` permite aplicar forças angulares diretamente para simular a rotação.

**Como aplicar o efeito:**

Na tacada, os parâmetros de `ShotTaken` são convertidos em forças e torques que atuam sobre o `RigidBody` da bola branca.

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

**Efeitos avançados:**

- **Efeito Magnus:** em geral, não vem pronto. Dá para implementá-lo com um sistema próprio que aplica uma `ExternalForce` à bola. A força, calculada como `F = k * cross(angular_velocity, linear_velocity)`, faz a bola descrever uma curva.
- **Atrito e amortecimento:** todas as bolas recebem os componentes `LinearDamping(0.5)` e `AngularDamping(0.8)` para simular a perda de rotação e velocidade pelo contato com o pano da mesa. É preciso ajustar esses valores com cuidado.

### 5. Casos especiais de sincronização de estado

Uma máquina de estados no Bevy controla o andamento do jogo com base nas mensagens do servidor.

- **Configuração inicial da mesa:**
  1. O Bevy se conecta ao WebSocket e envia `Serverbound::Ready`.
  2. O Bevy entra no estado `WaitingForState`.
  3. O Gleam envia `Clientbound::SetTableState`.
  4. O Bevy remove as bolas existentes e cria outras nas posições recebidas, aplicando os componentes `RigidBody` e `Collider`.

- **Bola na mão (posicionamento da bola branca):**
  1. O Gleam envia `Clientbound::PlaceCueBall`.
  2. O Bevy entra no estado `PlacingCueBall`. O `RigidBody` da bola branca passa a `Kinematic` e o `Collider` é desativado temporariamente ou movido para uma camada sem colisões.
  3. Um sistema atualiza o `Transform` da bola branca para que ela siga o cursor do mouse dentro da região enviada pelo servidor.
  4. Quando o jogador clica, o Bevy envia `Serverbound::CueBallPlaced` com a posição final.
  5. O Bevy espera uma nova mensagem `Clientbound::SetTableState` do Gleam para confirmar a posição e devolver o `RigidBody` da bola branca ao modo `Dynamic`.

- **Tratamento de faltas:**
  - Cabe ao Bevy apenas informar o resultado da simulação.
  - Depois da tacada, o Bevy envia `Serverbound::ShotResult`.
  - A lógica em Gleam determina se houve falta (por exemplo, se a bola branca caiu na caçapa ou se nenhuma bola tocou na tabela).
  - Se houver falta, o Gleam responde com `SetTableState` (para recriar as bolas, se necessário) e, em seguida, envia uma mensagem `PlaceCueBall` ao adversário.

- **Condições de fim de jogo:**
  - O Gleam acompanha as regras do jogo. Quando uma condição de vitória é satisfeita (por exemplo, encaçapar a bola 8 sem cometer falta), ele envia `Clientbound::GameEnd`.
  - O Bevy recebe a mensagem, entra no estado `GameOver` e pode mostrar o resultado na interface.

### 6. Sistema de métricas de desempenho

Uma camada de depuração sobre a tela mostra o desempenho em tempo real, informação essencial para a otimização.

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
- **Physics Steps:** para acompanhar os passos da simulação, incremente um contador em um recurso no ciclo de atualização da física com intervalo fixo.
- **Network Latency:** para medir a latência, registre os tempos de ida e volta das mensagens de ping e pong entre o cliente e o servidor.
- **Memory Usage:** a medição é mais complexa e exige bibliotecas específicas da plataforma ou ferramentas externas.
