# Integração com o ULTRA - Raciocínio em grafos de conhecimento para a VIVA

> **Arquivo do Elixir.** Esta página descreve a primeira versão da VIVA, escrita em Elixir. Esse código não está mais no repositório. A parte em Python continua em `services/ultra`, como pesquisa que o Gleam não chama. Veja na [Arquitetura](overview.md) como ela funciona hoje.

## Visão geral

O ULTRA (representações unificadas, aprendíveis e transferíveis) é um modelo fundacional de raciocínio em grafos de conhecimento que permite à VIVA prever ligações em estruturas de memória sem exemplos prévios (zero-shot).

## Referências

- **Artigo**: [Towards Foundation Models for Knowledge Graph Reasoning](https://arxiv.org/abs/2310.04562) (ICLR 2024)
- **GitHub**: [DeepGraphLearning/ULTRA](https://github.com/DeepGraphLearning/ULTRA)
- **HuggingFace**: [mgalkin/ultra_50g](https://huggingface.co/mgalkin/ultra_50g)
- **Licença**: MIT

## Arquitetura

### Modelo ULTRA

```
┌─────────────────────────────────────────────────────────────┐
│  ULTRA (168k parâmetros)                                    │
├─────────────────────────────────────────────────────────────┤
│  GNN do grafo de relações (6 camadas)                       │
│  - Aprende representações relativas das relações            │
│  - Dispensa embeddings de entidades                         │
├─────────────────────────────────────────────────────────────┤
│  NBFNet do grafo de entidades (6 camadas)                   │
│  - Troca condicional de mensagens                           │
│  - Kernel rspmm: O(V) em vez de O(E)                        │
└─────────────────────────────────────────────────────────────┘
```

### Integração com a VIVA

```
┌─────────────────────────────────────────────────────────────┐
│  Camada de memória da VIVA                                  │
├─────────────────────────────────────────────────────────────┤
│  Qdrant (vetores)        │    ULTRA (grafos)                │
│  - Busca semântica       │    - Inferência relacional       │
│  - Busca de embeddings   │    - Previsão de ligações        │
│  - O(log n)              │    - Raciocínio zero-shot        │
├─────────────────────────────────────────────────────────────┤
│  Dreamer (consolidação)                                     │
│  - Pontuação DRE para promover lembranças                   │
│  - ULTRA para descobrir cadeias causais                     │
│  - Híbrido: similaridade vetorial + raciocínio em grafos    │
└─────────────────────────────────────────────────────────────┘
```

## Arquitetura do serviço

### Serviço em Python (inferência com o ULTRA)

```
services/ultra/
├── server.py          # Servidor HTTP com FastAPI
├── ultra_engine.py    # Interface com o modelo
├── requirements.txt   # Dependências
├── Dockerfile         # Imagem do contêiner
└── docker-compose.yml # Implantação
```

**Endpoints:**

| Método | Caminho | Descrição |
|--------|------|-------------|
| `POST` | `/graph/build` | Constrói o grafo de conhecimento a partir das lembranças |
| `POST` | `/predict/link` | Prevê a ligação (h, r, ?) |
| `POST` | `/predict/relation` | Infere a relação (h, ?, t) |
| `POST` | `/score` | Avalia a plausibilidade da tripla |
| `POST` | `/path` | Encontra um caminho de raciocínio |
| `GET` | `/health` | Verifica a saúde do serviço |
| `GET` | `/stats` | Estatísticas do motor de inferência |

### Cliente em Elixir

```elixir
# Build graph from memories
VivaBridge.Ultra.build_graph(memories)

# Link prediction
VivaBridge.Ultra.predict_links("mem_1", "related_to", top_k: 5)

# Find reasoning path
VivaBridge.Ultra.find_path("event_1", "emotion_1", max_hops: 3)
```

## Casos de uso na VIVA

### 1. Consolidação da memória (Dreamer)

Durante os ciclos de sono, o ULTRA aprimora o processo de consolidação DRE:

```elixir
# Standard DRE score
dre_score = Mathematics.consolidation_score(memory_pad, baseline, importance, age, access)

# ULTRA enhancement: Check causal connections
{:ok, paths} = VivaBridge.Ultra.find_path(memory_id, "positive_outcome")
causal_boost = length(paths) * 0.05

# Final score combines both
final_score = dre_score + causal_boost
```

### 2. Causalidade emocional

Descobrir como os acontecimentos levam a estados emocionais:

```elixir
# Find path from event to emotion
VivaBridge.Ultra.find_path("user_praised_viva", "emotion_joy")
#=> [
  {head: "user_praised_viva", relation: "causes", tail: "memory_123"},
  {head: "memory_123", relation: "has_emotion", tail: "emotion_joy"}
]
```

### 3. Descoberta de relações entre lembranças

Inferir ligações implícitas entre lembranças:

```elixir
# What connects these two memories?
VivaBridge.Ultra.infer_relations("mem_early", "mem_recent")
#=> [{head: "mem_early", relation: "via_causes_related_to", tail: "mem_recent", score: 0.7}]
```

### 4. Previsão de desfechos de experiências

Prever desfechos prováveis com base em padrões do passado:

```elixir
# Given this stimulus, what emotions might follow?
VivaBridge.Ultra.predict_links("stimulus_criticism", "causes", top_k: 3)
#=> [
  {tail: "emotion_sadness", score: 0.8},
  {tail: "emotion_defensiveness", score: 0.6}
]
```

## Esquema do grafo

### Entidades

| Tipo | Descrição | Exemplo |
|------|-------------|---------|
| `memory` | Memória episódica/semântica | `mem_123` |
| `event` | Estímulo externo | `event_user_msg` |
| `emotion` | Estado emocional | `emotion_mem_123` |
| `emotion_type` | Categoria de emoção | `positive`, `negative`, `neutral` |

### Relações

| Relação | Origem | Destino | Descrição |
|----------|------|-----|-------------|
| `related_to` | memory | memory | Similaridade semântica |
| `causes` | event/memory | memory/emotion | Ligação causal |
| `has_emotion` | memory | emotion | Associação emocional |
| `is_type` | emotion | emotion_type | Classificação |

## Implantação

### Desenvolvimento local

```bash
cd services/ultra

# Install dependencies
pip install -r requirements.txt

# Run server
python server.py
```

### Docker

```bash
# Build image
docker build -t viva-ultra .

# Run with GPU
docker run -p 8765:8765 --gpus all viva-ultra
```

### Com Qdrant

```yaml
# docker-compose.yml
services:
  ultra:
    build: ./services/ultra
    ports:
      - "8765:8765"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]

  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"
```

## Configuração

### Elixir

```elixir
# config/config.exs
config :viva_bridge,
  ultra_url: "http://localhost:8765"
```

### Variáveis de ambiente

| Variável | Padrão | Descrição |
|----------|---------|-------------|
| `ULTRA_CHECKPOINT` | `ultra_50g.pth` | Checkpoint do modelo |
| `CUDA_VISIBLE_DEVICES` | `0` | Dispositivo de GPU |
| `ULTRA_PORT` | `8765` | Porta do servidor |

## Desempenho

### Tamanho do modelo

- **Parâmetros**: 168,000 (checkpoint de 2 MB)
- **Memória**: ~500 MB de VRAM para inferência
- **Latência**: ~10-50ms por previsão (GPU)

### Comparação com as alternativas

| Modelo | Parâmetros | Zero-shot | Indutivo |
|-------|------------|-----------|-----------|
| TransE | ~1M+ | ❌ | ❌ |
| DistMult | ~1M+ | ❌ | ❌ |
| NBFNet | ~2M | ❌ | ✅ |
| **ULTRA** | 168k | ✅ | ✅ |

## Trabalhos futuros

1. **Integração com o UltraQuery**: consultas lógicas complexas (AND, OR, NOT)
2. **Aprendizado contínuo**: atualizar o grafo à medida que as lembranças mudam
3. **Raciocínio hierárquico**: abstração em vários níveis
4. **Calibração da confiança**: estimar melhor a incerteza

## Citação

```bibtex
@inproceedings{galkin2023ultra,
    title={Towards Foundation Models for Knowledge Graph Reasoning},
    author={Mikhail Galkin and Xinyu Yuan and Hesham Mostafa and Jian Tang and Zhaocheng Zhu},
    booktitle={The Twelfth International Conference on Learning Representations},
    year={2024},
    url={https://openreview.net/forum?id=jVEoydFOl9}
}
```
