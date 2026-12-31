# Guia de desempenho do VIVA-QD

## Visão geral

Este guia mostra como otimizar o VIVA-QD para fazer o maior número possível de avaliações por segundo. A meta é de 320,000+ avaliações por segundo em uma RTX 4090.

## Requisitos de hardware

### Configuração mínima
- CPU: 8 núcleos, 16 threads
- GPU: NVIDIA RTX 3070 (8GB de VRAM)
- RAM: 32GB
- Armazenamento: SSD (para partidas a frio da BEAM)

### Configuração recomendada
- CPU: Intel i9-13900K / AMD Ryzen 9 7950X (24+ núcleos)
- GPU: NVIDIA RTX 4090 (24GB de VRAM)
- RAM: 64GB DDR5
- Armazenamento: SSD NVMe

### Configuração ideal
- A mesma da configuração recomendada
- Várias GPUs (suporte a múltiplas GPUs em desenvolvimento)
- 128GB de RAM para populações muito grandes

## Configuração de software

### Configuração do CUDA

```bash
# Verify CUDA installation
nvidia-smi
nvcc --version

# Set CUDA paths
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export PATH=$CUDA_HOME/bin:$PATH
```

### Ajustes da máquina virtual do Erlang

Crie o arquivo `vm.args`:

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

### Compilação do Rust

Em `native/viva_glands/Cargo.toml`:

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

Nunca coloque `panic = "abort"` em uma NIF: um panic do Rust derrubaria a VM inteira do Erlang, em vez de voltar como
erro.

Compile com:

```bash
RUSTFLAGS="-C target-cpu=native -C target-feature=+avx2,+fma" \
  cargo build --release
```

## Otimização do tamanho do lote

### Como encontrar o tamanho ideal do lote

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

### Resultados típicos por GPU

| GPU | Lote ideal | Peak Evals/sec | VRAM Usage |
|-----|---------------|----------------|------------|
| RTX 3070 | 2,000 | 145,000 | 6.5GB |
| RTX 3080 | 3,200 | 210,000 | 8.2GB |
| RTX 3090 | 4,000 | 265,000 | 14.1GB |
| RTX 4090 | 4,800 | 320,000 | 12.4GB |

### Equilíbrio entre uso de memória e taxa de processamento

```
VRAM Usage = base + (batch_size * per_genome)

onde:
  base = ~430MB (contexto CUDA, planos da cuFFT, matriz de projeção)
  per_genome = ~2.5KB (pesos + ativações + valores intermediários)
```

Para 24GB de VRAM:
```
max_batch = (24000 - 430) / 0.0025 = ~9.4M
practical_max = ~8000 (com uma folga para a cuFFT)
```

## Como reduzir o custo da transferência de dados

### Problema: a passagem entre Erlang e Rust

Cada chamada a uma NIF tem os seguintes custos:
- Conversão de List -> Vec (~2us por 1000 floats)
- Conversão de Vec -> List (~3us por 1000 floats)

### Solução 1: APIs em lote

Em vez de:
```gleam
// BAD: 1000 NIF calls
list.map(genomes, fn(g) {
  glands.project(handle, g.weights)
})
```

Use:
```gleam
// GOOD: 1 NIF call
glands.batch_project(handle, list.map(genomes, fn(g) { g.weights }))
```

### Solução 2: handles de recursos

Mantenha os recursos da GPU ativos entre as chamadas:

```gleam
// Initialize once
let handle = glands.init(config)

// Reuse handle for all operations
list.each(generations, fn(_) {
  let results = glands.batch_forward(handle, weights, inputs)
  // ...
})
```

### Solução 3: dirty schedulers

As NIFs usam dirty schedulers para não bloquear a BEAM:

```rust
#[rustler::nif(schedule = "DirtyCpu")]
fn glands_bind(...) -> ...
```

Assim, os processos do Erlang continuam rodando enquanto a GPU termina as operações.

## Estratégias de paralelização

### Nível 1: paralelismo entre processos do Erlang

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

### Nível 2: paralelismo em Rust com Rayon

```rust
// Parallel batch evaluation in Rust
pub fn batch_evaluate(weights: &[Vec<f32>], inputs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    weights.par_iter()
        .zip(inputs.par_iter())
        .map(|(w, i)| forward_single(w, i))
        .collect()
}
```

### Nível 3: paralelismo na GPU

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

### Nível 4: streams do CUDA (avançado)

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

## Otimização do uso de memória

### Como reduzir o consumo de memória das HRR

Se a HRR tiver dimensões demais:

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

### Compressão de genomas

Em populações grandes, comprima os genomas inativos:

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

### Poda do arquivo

Em execuções muito longas, remova as elites de baixa qualidade:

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

## Análise de desempenho

### Análise de desempenho do Erlang

```erlang
% In Erlang shell
fprof:trace(start).
% Run training
viva_trainer:train(50, Config).
fprof:trace(stop).
fprof:profile().
fprof:analyse([{dest, "profile.txt"}]).
```

### Análise de desempenho do Rust

```bash
# CPU profiling with perf
perf record -g ./target/release/benchmark
perf report

# CUDA profiling with nsys
nsys profile --stats=true ./target/release/benchmark
nsys-ui profile.qdrep
```

### Monitoramento do uso da GPU

```bash
# Real-time GPU monitoring
watch -n 0.5 nvidia-smi

# Detailed metrics
nvidia-smi dmon -s pucvmet -d 1

# With nvtop (recommended)
nvtop
```

## Problemas comuns de desempenho

### Problema 1: baixo uso da GPU

**Sintomas:** uso da GPU < 50%, mas a taxa de processamento não aumenta

**Causas:**
- Lote pequeno demais
- Gargalo na CPU durante a preparação dos dados
- Excesso de sincronização

**Soluções:**
1. Aumente o tamanho do lote
2. Use transferência assíncrona de dados
3. Organize o trabalho da CPU e da GPU em um pipeline

### Problema 2: troca excessiva de páginas de memória

**Sintomas:** o desempenho piora com o tempo e o uso de swap é alto

**Causas:**
- População grande demais para a RAM disponível
- Vazamentos de memória nas NIFs
- Construção ineficiente de termos do Erlang

**Soluções:**
1. Reduza o tamanho da população
2. Verifique se há vazamentos de memória no código Rust
3. Use handles de recursos em vez de termos grandes

### Problema 3: bloqueio dos escalonadores da BEAM

**Sintomas:** outros processos do Erlang param de responder

**Causas:**
- NIF rodando em um escalonador comum
- Redução demorada que não cede a vez a outros processos

**Soluções:**
1. Use `schedule = "DirtyCpu"` nas NIFs
2. Divida o trabalho em partes menores
3. Use NIFs assíncronas com callback

### Problema 4: redução de velocidade por aquecimento

**Sintomas:** o desempenho cai depois de um período de carga contínua

**Causas:**
- Superaquecimento da GPU
- Limites de temperatura da CPU

**Soluções:**
1. Melhore a circulação de ar no gabinete
2. Reduza um pouco o tamanho do lote
3. Faça pausas entre gerações para o hardware esfriar

## Benchmarks

### Suíte padrão de benchmarks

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

### Resultados esperados (RTX 4090)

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

## Lista de ajustes a conferir

Antes de rodar em produção:

- [ ] Driver CUDA atualizado para a versão mais recente
- [ ] Código Rust compilado com `--release` e as opções nativas da CPU
- [ ] Dirty schedulers da máquina virtual do Erlang habilitados
- [ ] Tamanho do lote otimizado para a GPU
- [ ] Uso de memória monitorado
- [ ] Margem até o limite de temperatura verificada
- [ ] Gravação de checkpoints configurada
- [ ] Nível de log adequado (não DEBUG)
- [ ] Limites de processos ampliados (opção `+P`)

## Referência rápida

### Metas de desempenho por domínio

| Domínio | Tamanho do lote | Target Evals/sec | Observações |
|--------|------------|------------------|-------|
| XOR | 1000 | 1,500,000 | Simples, a CPU pode ser mais rápida |
| MuJoCo | 2000 | 150,000 | Física complexa |
| Atari | 500 | 45,000 | Renderização de quadros |

### Previsão de uso de memória da GPU

| Componente | Tamanho |
|-----------|------|
| Contexto CUDA | 300MB |
| Planos da cuFFT | 50MB |
| Matriz de projeção | 128MB |
| Buffers de HRR (3x) | 192KB |
| Pesos do lote | 2.5KB/genoma |
| Ativações do lote | 1KB/genoma |
| **Custo adicional** | **~480MB** |
| **Por lote** | **~3.5KB/genoma** |
