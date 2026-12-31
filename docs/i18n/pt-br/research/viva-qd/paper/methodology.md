# 3. Metodologia

## 3.1 Arquitetura do sistema

O VIVA-QD usa uma arquitetura em camadas que distribui as responsabilidades entre quatro conjuntos de tecnologias:

```
+------------------------------------------------------------------+
|                      GLEAM (Camada de aplicação)                 |
|   - Representação do genoma NEAT com segurança de tipos          |
|   - Orquestração dos algoritmos de QD (MAP-Elites, seleção)      |
|   - Extração de descritores de comportamento                     |
+------------------------------------------------------------------+
                              |
                              v
+------------------------------------------------------------------+
|                    ERLANG/OTP (Camada de supervisão)             |
|   - Supervisão de processos (filosofia let-it-crash)             |
|   - Escalonamento da avaliação de genomas em paralelo            |
|   - Gestão de recursos e controle de fluxo por contrapressão     |
+------------------------------------------------------------------+
                              |
                              v
+------------------------------------------------------------------+
|                    NIFs EM RUST (Ponte com o código nativo)      |
|   - Preparação de tensores para transferência sem cópia          |
|   - Gestão segura do contexto da GPU entre threads               |
|   - Interface com a cuFFT para operações de HRR                  |
+------------------------------------------------------------------+
                              |
                              v
+------------------------------------------------------------------+
|                     CUDA (Camada de processamento)               |
|   - Propagação direta em lote nas redes neurais (burn-rs)        |
|   - Convolução circular via cuFFT                                |
|   - Kernels próprios para multiplicação de números complexos     |
+------------------------------------------------------------------+
```

### 3.1.1 Implementação em Gleam

Com a tipagem estática do Gleam na BEAM do Erlang, é possível escrever:

```gleam
/// Genome representation with innovation tracking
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

/// Connection gene with historical marking
pub type ConnectionGene {
  ConnectionGene(
    in_node: Int,
    out_node: Int,
    weight: Float,
    enabled: Bool,
    innovation: Int,  // Historical marking for crossover
  )
}
```

### 3.1.2 Interface das NIFs em Rust

A interface nativa dá acesso às operações da GPU pelo Gleam:

```rust
#[rustler::nif(schedule = "DirtyCpu")]
fn glands_bind(
    resource: ResourceArc<GlandsResource>,
    a: Vec<f32>,
    b: Vec<f32>,
) -> Result<Vec<f32>, String> {
    // GPU-accelerated circular convolution
    if let Some(ref gpu) = resource.hrr_gpu {
        gpu.lock()?.bind(&a, &b)
    } else {
        resource.hrr_cpu.lock()?.bind(&a, &b)
    }
}
```

## 3.2 Algoritmo HoloMAP-Elites

O HoloMAP-Elites estende o MAP-Elites com representações holográficas reduzidas para codificar os genomas.

### 3.2.1 Codificação holográfica do genoma

Cada genoma é projetado em um espaço de HRR de 8192 dimensões:

1. **Extração dos pesos**: reunir os pesos de todas as conexões em um vetor de características
2. **Projeção**: multiplicar pela matriz de projeção ortogonal (4096 x 8192)
3. **Normalização**: usar a norma L2 para levar o vetor à esfera unitária

```
HRR_vector = normalize(W_proj * flatten(genome_weights))
```

### 3.2.2 Extração dos descritores de comportamento

Os descritores de comportamento vêm das primeiras N dimensões do vetor HRR:

```gleam
pub fn hrr_to_behavior(hrr_vector: List(Float), dims: Int) -> Behavior {
  let features = list.take(hrr_vector, dims)
  novelty.behavior_from_features(features)
}
```

No domínio de referência, uso descritores 2D:
- **Dimensão 0**: ângulo médio das tacadas (normalizado)
- **Dimensão 1**: taxa de dispersão das bolas (diversidade de movimentos)

### 3.2.3 Atualização da grade com elitismo por célula

```
Algoritmo 1: atualização do HoloMAP-Elites
Entrada: grade G, genoma g, fitness f, comportamento b
Saída: grade atualizada G'

1. cell <- behavior_to_cell(b, G.size)
2. if cell not in G.cells:
3.     G.cells[cell] <- Elite(g, f, b)
4. else if f > G.cells[cell].fitness:
5.     G.cells[cell] <- Elite(g, f, b)
6. return G
```

## 3.3 Seleção híbrida do QD-NEAT

Proponho um mecanismo de seleção desacoplado que separa a avaliação de fitness da pressão de seleção dos pais.

### 3.3.1 Redução linear do peso

O peso w da novidade diminui de forma linear ao longo das gerações:

```
w(t) = w_initial - (t / T_anneal) * (w_initial - w_final)

onde:
  w_initial = 0.7  (foco na exploração)
  w_final = 0.3    (foco no aproveitamento das soluções encontradas)
  T_anneal = 50    (período de redução do peso)
```

### 3.3.2 Seleção de pais a partir do arquivo

A seleção dos pais recorre a duas fontes com probabilidade w:

```
Algoritmo 2: seleção desacoplada
Entrada: arquivo A, população P, novelty_weight w
Saída: genoma de um dos pais

1. r <- uniform_random(0, 1)
2. if r < w:
3.     // Seleção por diversidade: célula aleatória
4.     cell <- random_choice(A.occupied_cells)
5.     return A.cells[cell].genome
6. else:
7.     // Seleção da elite: maior fitness
8.     elites <- sort_by_fitness(A.cells, descending=True)
9.     return tournament_select(elites[:5])
```

### 3.3.3 Operadores de mutação do NEAT

Depois da seleção dos pais, aplico as mutações padrão do NEAT:

| Mutação | Taxa | Descrição |
|----------|------|-------------|
| Perturbação dos pesos | 0.9 | Adiciona ruído gaussiano aos pesos existentes |
| Reinicialização do peso | 0.05 | Substitui o peso por um novo valor aleatório |
| Adição de nó | 0.03 | Divide uma conexão existente ao inserir um novo nó oculto |
| Adição de conexão | 0.05 | Cria uma conexão entre nós que não estavam ligados |
| Desativação de conexão | 0.01 | Desativa uma conexão escolhida ao acaso |

## 3.4 Pipeline de avaliação acelerada por GPU

### 3.4.1 Propagação direta em lote nas redes neurais

O backend burn-rs processa várias redes ao mesmo tempo:

```rust
pub fn batch_forward(
    weights_batch: Vec<Vec<f32>>,
    inputs_batch: Vec<Vec<f32>>,
    architecture: Vec<usize>,
) -> Vec<Vec<f32>> {
    // Stack into tensors [batch, features]
    let weights_tensor = stack_weights(&weights_batch, &architecture);
    let inputs_tensor = Tensor::from_data(inputs_batch);

    // Batched matmul + activation
    for layer in architecture.windows(2) {
        inputs_tensor = inputs_tensor.matmul(&weights_tensor[layer])
            .relu();  // or sigmoid for output layer
    }

    inputs_tensor.into_data().to_vec()
}
```

### 3.4.2 Operações de HRR com a cuFFT

A convolução circular usada na associação de vetores HRR é feita com a cuFFT:

```rust
fn bind_gpu(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>, String> {
    // 1. Copy to GPU as complex
    cuda::memcpy_htod_sync(self.d_a, &to_complex(a))?;
    cuda::memcpy_htod_sync(self.d_b, &to_complex(b))?;

    // 2. Forward FFT
    cufft::exec_c2c(self.plan, self.d_a, self.d_a, CUFFT_FORWARD)?;
    cufft::exec_c2c(self.plan, self.d_b, self.d_b, CUFFT_FORWARD)?;

    // 3. Element-wise complex multiplication (custom kernel)
    self.complex_mul_kernel(false)?;

    // 4. Inverse FFT
    cufft::exec_c2c(self.plan, self.d_result, self.d_result, CUFFT_INVERSE)?;

    // 5. Copy back and extract real part
    cuda::memcpy_dtoh_sync(&mut result, self.d_result)?;
    Ok(extract_real(&result))
}
```

### 3.4.3 Simulações de física em lote

A integração com o Jolt Physics permite rodar simulações em paralelo:

```gleam
// The loop for each genome. viva/lifecycle/burn_physics runs it for the whole population in one NIF call.
let results = list.map(genomes, fn(genome) {
  let env = environment.new()
  let episode = fitness.new_episode()

  list.fold(range(1, shots_per_episode), #(0.0, table, episode), fn(acc, _) {
    let inputs = encode_inputs(acc.1)
    let outputs = neat.forward(genome, inputs)
    let shot = decode_outputs(outputs)

    let #(fitness, new_table, new_ep) =
      fitness.evaluate(acc.1, shot, max_steps)

    #(acc.0 +. fitness, new_table, new_ep)
  })
})
```

## 3.5 Especificação do domínio

### 3.5.1 Representação do estado (8 entradas)

| Entrada | Intervalo | Descrição |
|-------|-------|-------------|
| cue_x | [-1, 1] | Posição do objeto principal no eixo X (normalizada) |
| cue_z | [-1, 1] | Posição do objeto principal no eixo Z (normalizada) |
| target_x | [-1, 1] | Posição da característica-alvo no eixo X |
| target_z | [-1, 1] | Posição da característica-alvo no eixo Z |
| pocket_angle | [-1, 1] | Característica angular em relação ao alvo (normalizada por pi) |
| pocket_dist | [-1, 1] | Distância até a característica-alvo (normalizada) |
| target_value | [-1, 1] | Valor escalar do alvo mapeado para [-1,1] |
| balls_left | [-1, 1] | Quantidade de objetos-alvo restantes (normalizada) |

### 3.5.2 Espaço de ações (3 saídas)

| Saída | Intervalo | Descrição |
|--------|-------|-------------|
| angle_adj | [0, 1] | Ajuste angular (mapeado)
| power | [0, 1] | Coeficiente de força |
| english | [0, 1] | Coeficiente de rotação |

### 3.5.3 Função de fitness

```
fitness = sum(shot_rewards) where:

shot_reward =
    25.0 * task_reward +
    10.0 * approach_bonus +
    5.0 * combo_bonus +
    -15.0 * if_scratch
```

O bônus de aproximação recompensa as tacadas que deixam a bola branca mais perto do próximo alvo, o que permite planejar várias jogadas à frente.
