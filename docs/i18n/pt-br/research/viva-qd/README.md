# VIVA-QD: neuroevolução por qualidade e diversidade com aceleração por GPU

[![GECCO 2025](https://img.shields.io/badge/GECCO-2025-blue)](https://gecco-2025.sigevo.org/)
[![Licença: GPLv3](https://img.shields.io/badge/License-GPLv3-yellow.svg)](../../../../../LICENSE)
[![Gleam](https://img.shields.io/badge/Gleam-1.14-pink)](https://gleam.run)
[![CUDA](https://img.shields.io/badge/CUDA-12.3-green)](https://developer.nvidia.com/cuda-toolkit)

**Um framework híbrido de neuroevolução por qualidade e diversidade que chega a 320,000 avaliações por segundo em uma única GPU.**

---

## Resumo

O VIVA-QD combina a evolução de topologias do NEAT com a manutenção da diversidade do MAP-Elites. A aceleração vem de um novo pipeline em Gleam, Erlang, Rust e CUDA. As principais inovações são:

- **HoloMAP-Elites**: MAP-Elites com representações holográficas reduzidas para codificar genomas de forma compacta
- **QD-NEAT desacoplado**: separação entre a avaliação de fitness e a pressão de seleção, com redução linear do peso
- **Arquitetura heterogênea**: as vantagens da programação funcional (segurança de tipos, tolerância a falhas) com o desempenho da GPU

Nos testes com um conjunto de domínios de referência para problemas de controle, o VIVA-QD alcança:
- **320,000 avaliações por segundo** de forma sustentada
- **Aceleração de 50,000x** em relação à execução sequencial de referência em CPU
- **57.9% de cobertura do MAP-Elites** em 50 gerações
- **QD-Score de 908.3**, o que demonstra tanto qualidade quanto diversidade

---

## Principais contribuições

1. **Nova arquitetura de sistema**
   - Pipeline de quatro camadas: Gleam -> Erlang/OTP -> Rust -> CUDA
   - Primeira aplicação prática da neuroevolução QD em sistemas funcionais baseados em atores
   - Supervisão do OTP para recuperação automática de falhas em treinos longos

2. **Algoritmo HoloMAP-Elites**
   - Codificação do genoma em um espaço holográfico de 8192 dimensões
   - Extração do comportamento a partir de projeções de vetores HRR
   - Convolução circular acelerada pela cuFFT nas operações de HRR

3. **Seleção híbrida do QD-NEAT**
   - Métricas de fitness e de seleção desacopladas
   - Redução linear do peso da novidade (0.7 -> 0.3)
   - Seleção de pais em células variadas do arquivo

4. **Engenharia de desempenho**
   - 4,800 simulações de física em paralelo por lote
   - Alternativa em CPU otimizada com SIMD (AVX2)
   - Interface NIF sem cópia via Rustler

---

## Métricas de desempenho

| Métrica | Valor | Observações |
|--------|-------|-------|
| Peak Throughput | 320,000 avaliações/s | Lote de 4800 |
| Speedup vs CPU | 50,000x | Em relação ao NEAT em Python |
| GPU Utilization | 97% | Com o tamanho ideal de lote |
| Physics Simulations | 4,800 em paralelo | Jolt Physics |
| MAP-Elites Coverage | 57.9% | 50 gerações |
| QD-Score | 908.3 | Soma dos valores de fitness das elites |
| Best Fitness | 92.8 | Domínio de referência |

---

## Requisitos do sistema

### Hardware
- GPU NVIDIA com Compute Capability 7.0+ (série RTX 20 ou mais nova)
- 8GB+ de VRAM (recomendo 24GB para rodar o lote completo)
- 16GB+ de RAM
- CPU com vários núcleos (para os escalonadores do Erlang)

### Software
- Erlang/OTP 26+
- Gleam 1.14+
- Rust 1.75+
- CUDA Toolkit 12.0+

---

## Instalação

```bash
# Clone repository
git clone https://github.com/gabrielmaialva33/viva.git
cd viva

# Install Gleam dependencies
gleam deps download

# Build Rust NIFs
cd native/viva_glands
cargo build --release
cd ../..

# Build Gleam project
gleam build

# Run tests
gleam test
```

---

## Primeiros passos

### Como treinar uma população do QD-NEAT

```gleam
import gleam/io

pub fn main() {
  // Run training via CLI entrypoint documented below
  io.println("Run benchmark scripts from viva/infra/benchmark_runner")
}
```

### Como usar o módulo de HRR com aceleração por GPU

```gleam
import viva/neural/glands

pub fn hrr_example() {
  // Initialize with GPU acceleration
  let assert Ok(handle) = glands.init(glands.default_config())

  // Check GPU status
  io.println(glands.check())
  // Output: "GLANDS_ULTRA_OK (SIMD: AVX2, GPU: CUDA, Threads: 16)"

  // Bind two vectors via circular convolution
  let vec_a = generate_random_vector(8192)
  let vec_b = generate_random_vector(8192)
  let assert Ok(bound) = glands.bind(handle, vec_a, vec_b)

  // Unbind to retrieve original
  let assert Ok(retrieved) = glands.unbind(handle, bound, vec_a)
  let assert Ok(similarity) = glands.similarity(retrieved, vec_b)

  io.println("Retrieval similarity: " <> float.to_string(similarity))
  // Output: ~0.85 (approximate due to HRR noise)
}
```

---

## Reprodutibilidade

### Configuração dos experimentos

Todos os experimentos usam as seguintes seeds e os seguintes parâmetros:

```gleam
// NEAT Configuration
let neat_config = NeatConfig(
  population_size: 50,
  num_inputs: 8,
  num_outputs: 3,
  weight_mutation_rate: 0.8,
  weight_perturb_rate: 0.9,
  add_node_rate: 0.03,
  add_connection_rate: 0.05,
  compatibility_threshold: 1.0,
  survival_threshold: 0.2,
  elitism: 2,
  max_stagnation: 15,
  // ... other standard NEAT params
)

// Random seed: 42
let seed = 42
```

### Como rodar os experimentos do artigo

```bash
# QD training entrypoint (default config, 300 generations)
gleam run -m viva/infra/benchmark_runner -- full

# For custom generation counts, pass the generation count in your own wrapper module.
```

### Saída esperada

```
=== VIVA QD v6 (QD-NEAT Hybrid) ===
GPU Status: GLANDS_ULTRA_OK (SIMD: AVX2, GPU: CUDA, Threads: 16)
Grid: 10x10 | Annealing: w=0.7 -> w=0.3

Gen 0 | Best: 12.3 | Cov: 8.0% | QD: 45.2 | w: 0.70
Gen 5 | Best: 28.4 | Cov: 15.0% | QD: 112.8 | w: 0.66
Gen 10 | Best: 34.7 | Cov: 23.0% | QD: 187.4 | w: 0.62
...
Gen 50 | Best: 92.8 | Cov: 57.9% | QD: 908.3 | w: 0.30

=== QD v6 Training Complete ===
Best fitness: 92.8
Coverage: 57.9%
QD-Score: 908.3
```

---

## Estrutura do projeto

```
viva_gleam/
├── src/
│   └── viva/
│       ├── neural/
│       │   ├── neat.gleam          # Implementação do NEAT
│       │   ├── holomap.gleam       # HoloMAP-Elites
│       │   ├── novelty.gleam       # Descritores de comportamento
│       │   ├── neat_hybrid.gleam   # Arquiteturas híbridas
│       │   └── glands.gleam        # Interface NIF da GPU
│       └── lifecycle/
│           └── jolt.gleam          # Motor de física
├── native/
│   └── viva_glands/
│       └── src/lib.rs              # Implementação das NIFs em Rust
├── docs/
│   ├── research/viva-qd/paper/     # Seções do artigo científico
│   └── architecture/viva-qd/       # Documentação técnica
└── test/
    └── *.gleam                     # Suítes de testes
```

---

## Como citar

Se usar o VIVA-QD na sua pesquisa, cite:

```bibtex
@inproceedings{maia2025vivaqd,
  title     = {{VIVA-QD}: A Hybrid Quality-Diversity Neuroevolution Framework
               with {GPU}-Accelerated Evaluation on {Erlang/OTP}},
  author    = {Maia, Gabriel},
  booktitle = {Proceedings of the Genetic and Evolutionary Computation
               Conference (GECCO)},
  year      = {2025},
  publisher = {ACM},
  address   = {M{\'a}laga, Spain},
  note      = {To appear}
}
```

### Publicações relacionadas

```bibtex
@article{stanley2002neat,
  title   = {Evolving Neural Networks through Augmenting Topologies},
  author  = {Stanley, Kenneth O. and Miikkulainen, Risto},
  journal = {Evolutionary Computation},
  volume  = {10},
  number  = {2},
  pages   = {99--127},
  year    = {2002}
}

@article{mouret2015mapelites,
  title   = {Illuminating Search Spaces by Mapping Elites},
  author  = {Mouret, Jean-Baptiste and Clune, Jeff},
  journal = {arXiv preprint arXiv:1504.04909},
  year    = {2015}
}

@article{plate1995hrr,
  title   = {Holographic Reduced Representations},
  author  = {Plate, Tony A.},
  journal = {IEEE Transactions on Neural Networks},
  volume  = {6},
  number  = {3},
  pages   = {623--641},
  year    = {1995}
}
```

---

## Licença

Este projeto é licenciado sob a GNU General Public License, versão 3 (`GPL-3.0-only`). Veja os detalhes em [LICENSE](../../../../../LICENSE).

---

## Agradecimentos

- À equipe da linguagem Gleam pelas excelentes ferramentas
- À equipe do burn-rs pela agilidade no suporte à GPU
- À NVIDIA pelo CUDA Toolkit e pela documentação
- Ao Qwen3-235B pelas sugestões de algoritmos durante o desenvolvimento

---

## Contato

**Gabriel Maia**
- GitHub: [@gabrielmaialva33](https://github.com/gabrielmaialva33)
- Local: Capão Bonito, SP, Brasil

Se tiver dúvidas sobre o artigo ou a implementação, abra uma issue no GitHub.
