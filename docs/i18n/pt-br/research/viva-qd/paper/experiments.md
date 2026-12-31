# 4. Experimentos

## 4.1 Configuração dos experimentos

### 4.1.1 Configuração de hardware

Rodei todos os experimentos em uma única máquina:

| Componente | Especificação |
|-----------|--------------|
| CPU | Intel Core i9-13900K (24 núcleos, 32 threads) |
| GPU | NVIDIA GeForce RTX 4090 (16,384 núcleos CUDA, 24GB de VRAM) |
| RAM | 64GB DDR5-5600 |
| Armazenamento | SSD NVMe de 2TB (Samsung 990 PRO) |
| Sistema operacional | Ubuntu 22.04 LTS (WSL2 no Windows 11) |

### 4.1.2 Configuração de software

| Software | Versão |
|----------|---------|
| Gleam | 1.14.0 |
| Erlang/OTP | 27.0 |
| Rust | 1.75.0 |
| CUDA | 12.3 |
| cuDNN | 8.9.7 |
| burn-rs | 0.13.0 |
| Jolt Physics | 5.0.0 |

### 4.1.3 Hiperparâmetros

**Configuração do NEAT:**
```
population_size: 50
num_inputs: 8
num_outputs: 3
weight_mutation_rate: 0.8
weight_perturb_rate: 0.9
add_node_rate: 0.03
add_connection_rate: 0.05
compatibility_threshold: 1.0
survival_threshold: 0.2
elitism: 2
```

**Configuração de QD:**
```
grid_size: 10 x 10 (100 células)
initial_novelty_weight: 0.7
final_novelty_weight: 0.3
annealing_generations: 50
shots_per_episode: 3
max_steps_per_shot: 200
```

## 4.2 Resultados dos benchmarks

### 4.2.1 Taxa de avaliações

Medi o número de avaliações por segundo com lotes de vários tamanhos:

| Tamanho do lote | Evals/sec | GPU Util | Memória |
|------------|-----------|----------|--------|
| 100 | 45,000 | 23% | 1.2 GB |
| 500 | 156,000 | 67% | 2.8 GB |
| 1,000 | 248,000 | 84% | 4.1 GB |
| 2,000 | 298,000 | 92% | 6.3 GB |
| 4,800 | 320,000 | 97% | 12.4 GB |
| 8,000 | 312,000 | 98% | 18.2 GB |

**Pico de 320,000 avaliações por segundo com lotes de 4,800**

A taxa se estabiliza em 4,800, sinal de que a GPU atingiu a ocupação ideal. Lotes maiores aumentam o custo de transferência de memória sem trazer ganhos de paralelismo.

### 4.2.2 Análise da aceleração

Comparação com as implementações de referência:

| Implementação | Evals/sec | Speedup |
|----------------|-----------|---------|
| NEAT em Python (CPU) | 6.4 | 1x (referência) |
| NEAT em Gleam (CPU) | 12.1 | 1.9x |
| NEAT em Gleam (Rust SIMD) | 847 | 132x |
| VIVA-QD (GPU) | 320,000 | 50,000x |

Com a aceleração de 50,000x, treinos que levariam semanas na CPU terminam em minutos.

### 4.2.3 Latência por componente

Análise da latência de uma avaliação:

| Componente | Latência (us) | % do total |
|-----------|--------------|---------|
| Simulação de física | 1.8 | 57.7% |
| Propagação direta na rede neural | 0.6 | 19.2% |
| Cálculo do fitness | 0.4 | 12.8% |
| Preparação dos dados para transferência | 0.2 | 6.4% |
| Atualização da grade | 0.12 | 3.9% |
| **Total** | **3.12** | **100%** |

A simulação de física consome a maior parte do tempo, o que sugere concentrar as próximas otimizações em acelerar a física com a GPU.

## 4.3 Resultados de qualidade e diversidade

### 4.3.1 Progresso do treino

Treino de 50 gerações com o QD v6 (híbrido QD-NEAT):

| Geração | Best Fitness | Coverage | QD-Score | Peso da novidade |
|------------|--------------|----------|----------|----------------|
| 0 | 12.3 | 8.0% | 45.2 | 0.70 |
| 10 | 34.7 | 23.0% | 187.4 | 0.62 |
| 20 | 52.1 | 38.0% | 412.8 | 0.54 |
| 30 | 68.4 | 48.0% | 624.1 | 0.46 |
| 40 | 81.2 | 54.0% | 789.5 | 0.38 |
| 50 | 92.8 | 57.9% | 908.3 | 0.30 |

### 4.3.2 Estatísticas finais do arquivo

Depois de 50 gerações:

```
=== QD v6 Training Complete ===
Best fitness: 92.8
Coverage: 57.9%
QD-Score: 908.3
Cells filled: 58/100
Average elite fitness: 15.66
Median elite fitness: 12.4
Fitness std: 18.2
```

### 4.3.3 Visualização do espaço de comportamentos

A grade 10x10 do MAP-Elites mostra a cobertura ao longo das dimensões do comportamento:

```
Ângulo da tacada (hit_angle)
    0.0   0.2   0.4   0.6   0.8   1.0
    +-----+-----+-----+-----+-----+
1.0 | ### | ### | ### |     | ### |
    +-----+-----+-----+-----+-----+
0.8 | ### | ### | ### | ### | ### |
    +-----+-----+-----+-----+-----+
0.6 | ### | ### |     | ### | ### |  Taxa de
    +-----+-----+-----+-----+-----+  dispersão
0.4 | ### |     | ### | ### | ### |
    +-----+-----+-----+-----+-----+
0.2 | ### | ### | ### | ### |     |
    +-----+-----+-----+-----+-----+
0.0 |     | ### | ### | ### | ### |
    +-----+-----+-----+-----+-----+

### = célula ocupada por uma elite
    = célula vazia
```

### 4.3.4 Estudo de ablação

Comparação das variantes do algoritmo:

| Variante | Coverage | QD-Score | Best Fitness |
|---------|----------|----------|--------------|
| NEAT puro (sem QD) | 12.0% | 124.5 | 78.3 |
| MAP-Elites (aleatório) | 42.0% | 523.7 | 45.2 |
| QD v3 (desacoplado) | 51.0% | 712.4 | 84.1 |
| QD v6 (híbrido) | 57.9% | 908.3 | 92.8 |
| QD v9 (GPU-NES) | 62.0% | 1012.7 | 98.4 |

**Principais resultados:**
- Com QD, a cobertura chega a 4.8x a do NEAT puro
- A seleção desacoplada acrescenta 9 pontos percentuais de cobertura
- O híbrido NEAT-QD alcança o melhor equilíbrio
- O NES acelerado por GPU (v9) traz ganhos adicionais

## 4.4 Análise da diversidade de comportamentos

### 4.4.1 Diversidade de fenótipos

Análise das estratégias encontradas em todo o arquivo:

| Grupo | Comportamento | Quantidade | Avg Fitness | Descrição da estratégia |
|---------|----------|-------|-------------|---------------------|
| A | Ângulo pequeno, pouca dispersão | 12 | 23.4 | Tacadas cuidadosas de posicionamento |
| B | Ângulo pequeno, muita dispersão | 8 | 18.7 | Tacadas de abertura |
| C | Ângulo grande, pouca dispersão | 15 | 31.2 | Tacadas diretas para a caçapa |
| D | Ângulo grande, muita dispersão | 11 | 12.1 | Tacadas de combinação arriscadas |
| E | Ângulo e dispersão médios | 12 | 28.9 | Estratégias versáteis e equilibradas |

### 4.4.2 Evolução da complexidade do genoma

Complexidade da topologia das redes ao longo das gerações:

| Geração | Avg Nodes | Avg Connections | Avg Hidden |
|------------|-----------|-----------------|------------|
| 0 | 12.0 | 27.0 | 0.0 |
| 10 | 13.2 | 31.4 | 1.2 |
| 25 | 14.8 | 38.7 | 2.8 |
| 50 | 16.4 | 45.2 | 4.4 |

A complexidade das redes cresce pouco, em linha com o princípio de complexificação do NEAT.

## 4.5 Avaliação da tolerância a falhas

### 4.5.1 Recuperação de falhas

Injetei falhas para testar a supervisão do OTP:

| Tipo de falha | Tempo de recuperação | Perda de dados |
|--------------|---------------|-----------|
| Falha de uma NIF | 12ms | 0 genomas |
| Falta de memória no CUDA | 45ms | Lote atual |
| Tempo limite do processo excedido | 8ms | 0 genomas |
| Reinício do nó | 2.1s | Último checkpoint |

A árvore de supervisão consegue isolar as falhas e evitar o efeito cascata.

### 4.5.2 Estabilidade em execuções longas

Treino contínuo de 24 horas:

```
Total evaluations: 27.6 billion
NIF crashes: 3
CUDA errors: 7
Recoveries: 10/10 (100%)
Archive integrity: Maintained
Final coverage: 89.2%
```

## 4.6 Comparação com o estado da arte

Comparação com benchmarks de QD publicados (quando aplicável):

| Sistema | Domínio | Evals/sec | Coverage | Observações |
|--------|--------|-----------|----------|-------|
| CMA-ME | Arm Repertoire | 8,500 | 68% | Só CPU |
| PGA-MAP-Elites | QDax Suite | 125,000 | 71% | JAX/TPU |
| VIVA-QD | Domínio de controle | 320,000 | 57.9% | RTX 4090 |

Nota: como os domínios são diferentes, a comparação direta tem limites. A cobertura do VIVA-QD é menor porque as recompensas esparsas dificultam a tarefa do benchmark. A vantagem em avaliações por segundo permite explorar mais o espaço de busca.
