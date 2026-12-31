# Referência da API de Raciocínio Ultra

> **Arquivo do Elixir.** Esta página descreve a primeira versão da VIVA, escrita em Elixir. Esse código não está mais no repositório. A parte em Python continua em `services/ultra`, como pesquisa que o Gleam não chama. Veja na [Arquitetura](../overview.md) como ela funciona hoje.

> *Grafo de Conhecimento & Inferência Profunda*

**Ultra** é o "Motor de Raciocínio". Ele usa Redes Neurais de Grafos (GNN) para inferir links ausentes na memória da VIVA e prever relacionamentos causais.

## Funcionalidades
- **Previsão de Link Zero-Shot**: Pode adivinhar `(Sujeito, Relacao, ?)` sem treinamento explícito naquele fato específico.
- **Embedding Narrativo**: Converte texto em vetores semânticos compatíveis com o Cortex Líquido.
- **CogGNN**: Rede Neural de Grafos Cognitiva para raciocínio emocional com integração ao Global Workspace.
- **Proteção de Memória EWC**: Elastic Weight Consolidation para prevenir esquecimento catastrófico.
- **Processamento Temporal Mamba-2**: Modelagem de sequências em tempo linear para histórico de memórias.
- **Fine-Tuning DoRA**: Adaptação de baixo rank com decomposição de pesos para embeddings emocionais.

---

## API Elixir (`VivaBridge.Ultra`)

### Funções Principais

#### `ping/0`
Verifica disponibilidade do serviço.
```elixir
VivaBridge.Ultra.ping()
# Retorna: %{"status" => "pong", "loaded" => true}
```

#### `infer_relations/2`
Extrai/Infere relacionamentos de um texto.
```elixir
{:ok, relations} = VivaBridge.Ultra.infer_relations("Gabriel", "Ventilador")
# Retorna: [%{head: "Gabriel", relation: "repair", tail: "Ventilador"}]
```

#### `predict_links/3`
Prevê a cauda de uma tripla.
```elixir
{:ok, predictions} = VivaBridge.Ultra.predict_links("VIVA", "sente", 10)
# Retorna: %{"triples" => [%{head: "VIVA", relation: "sente", tail: "Feliz", score: 0.95}, ...]}
```

#### `embed/1`
Obtém vetor de embedding para texto (384-dim MiniLM).
```elixir
{:ok, vector} = VivaBridge.Ultra.embed("Eu me sinto viva.")
# Retorna: {:ok, [0.123, -0.456, ...]} (384 dimensões)
```

#### `find_path/3`
Encontra caminho de raciocínio multi-hop entre entidades.
```elixir
{:ok, path} = VivaBridge.Ultra.find_path("VIVA", "Gabriel", 3)
# Retorna: %{"path" => [%{head: "VIVA", relation: "conhece", tail: "Gabriel"}]}
```

#### `build_graph/1`
Atualiza o Grafo de Conhecimento com novas memórias.
```elixir
{:ok, stats} = VivaBridge.Ultra.build_graph(memories)
# Retorna: %{"stats" => %{nodes: 150, edges: 300}}
```

---

## CogGNN (Rede Neural de Grafos Cognitiva)

Arquitetura GNN de 3 camadas inspirada no NeuCFlow (arXiv:1905.13049) que modela consciência como passagem de mensagens através de um grafo de conhecimento.

### Arquitetura
```
Camada 1 (Inconsciente): Fusão sensorial de fundo via GAT (4 cabeças)
Camada 2 (Consciente):   Raciocínio ativo com modulação emocional (2 cabeças)
Camada 3 (Atenção):      Seleção de foco para broadcast do Global Workspace
```

A rede integra o estado emocional PAD em todas as representações de nós, permitindo que o contexto emocional module os padrões de atenção do grafo.

### `init_cog_gnn/2`
Inicializa a GNN Cognitiva para raciocínio de grafos emocionais.

**Parâmetros:**
- `in_dim` - Dimensão do embedding de entrada (padrão: 384 para MiniLM)
- `hidden_dim` - Dimensão da camada oculta (padrão: 64)

```elixir
{:ok, true} = VivaBridge.Ultra.init_cog_gnn()
# Com dimensões customizadas:
{:ok, true} = VivaBridge.Ultra.init_cog_gnn(768, 128)
```

### `propagate/3`
Executa passagem de mensagens GNN com contexto emocional (estado PAD).

Propaga um pensamento através do grafo de conhecimento, usando o estado emocional PAD para modular a atenção. Retorna os nós mais atendidos representando o "foco consciente".

**Parâmetros:**
- `concept` - O conceito/pensamento a propagar (string)
- `pad` - Mapa do estado emocional PAD com chaves `:pleasure`, `:arousal`, `:dominance`
- `top_k` - Número de nós mais atendidos a retornar (padrão: 5)

```elixir
{:ok, result} = VivaBridge.Ultra.propagate(
  "medo",
  %{pleasure: -0.3, arousal: 0.7, dominance: -0.2}
)
# Retorna:
# {:ok, %{
#   "attended_nodes" => ["mem_fear_1", "mem_anxiety_2"],
#   "attention_scores" => [0.85, 0.72],
#   "updated_concept" => "mem_fear_1"
# }}
```

### `propagate_query/3`
Propagação condicionada por query através do grafo de conhecimento.

Combina atenção GNN com similaridade de query para recuperação focada. Útil quando buscando conceitos específicos em contexto emocional.

**Parâmetros:**
- `query` - String de consulta para encontrar nós relevantes
- `pad` - Mapa do estado emocional PAD
- `top_k` - Número de resultados (padrão: 5)

```elixir
{:ok, result} = VivaBridge.Ultra.propagate_query(
  "o que me faz feliz?",
  %{pleasure: 0.2, arousal: 0.3, dominance: 0.1}
)
# Retorna:
# {:ok, %{
#   "query" => "o que me faz feliz?",
#   "results" => [
#     %{"entity" => "música", "combined_score" => 0.89, "attention" => 0.75, "similarity" => 0.92},
#     ...
#   ]
# }}
```

### `conscious_focus/0`
Obtém o foco consciente atual da atenção GNN.

Retorna os nós com maior atenção da última propagação, representando o "foco consciente" atual no Global Workspace.

```elixir
{:ok, focus} = VivaBridge.Ultra.conscious_focus()
# Retorna: {:ok, ["mem_fear_1", "mem_anxiety_2", "emotion_sad"]}
```

---

## EWC (Elastic Weight Consolidation)

Implementa proteção de memória para prevenir esquecimento catastrófico durante aprendizado contínuo (Kirkpatrick et al. 2017).

### Conceitos-Chave
- **Informação de Fisher**: Mede a importância de cada dimensão do embedding
- **Score de Consolidação**: Quão importante é uma memória (do scoring DRE do Dreamer)
- **Penalidade EWC**: `L_ewc = lambda/2 * SUM(F_i * (theta_i - theta*_i)^2)`

### Configuração
| Parâmetro | Padrão | Descrição |
|-----------|--------|-----------|
| `lambda_ewc` | 0.4 | Força da regularização |
| `min_consolidation_score` | 0.7 | Score DRE mínimo para proteger |
| `max_protected_memories` | 1000 | Contagem máxima de memórias protegidas |
| `decay_rate` | 0.01 | Decaimento da info de Fisher por ciclo |

### `protect_memory/4`
Protege uma memória consolidada com EWC.

Chamado pelo Dreamer após consolidação de memória. Usa Informação de Fisher para identificar dimensões importantes do embedding e protegê-las.

**Parâmetros:**
- `memory_id` - ID do ponto no Qdrant
- `embedding` - Embedding da memória (lista de 384 floats)
- `related_embeddings` - Embeddings de memórias relacionadas (lista de listas)
- `consolidation_score` - Score DRE do Dreamer (0.0 - 1.0)

```elixir
{:ok, result} = VivaBridge.Ultra.protect_memory(
  "mem_abc123",
  embedding,          # [0.1, -0.2, ...] (384 dims)
  related_embeddings, # [[0.1, ...], [0.2, ...]]
  0.85                # Score de consolidação alto
)
# Retorna se protegido:
# {:ok, %{
#   "protected" => true,
#   "qdrant_payload" => %{
#     "ewc_fisher_info" => [...],
#     "ewc_baseline_embedding" => [...],
#     "ewc_consolidation_score" => 0.85,
#     "ewc_consolidated_at" => 1705936800.0
#   }
# }}
# Retorna se não protegido:
# {:ok, %{"protected" => false, "reason" => "score 0.50 < min 0.7"}}
```

### `ewc_penalty/2`
Calcula penalidade EWC para um embedding novo/modificado.

Usado para avaliar quanto um novo embedding afetaria memórias protegidas.

**Parâmetros:**
- `embedding` - O novo embedding a avaliar (lista de floats)
- `affected_memory_ids` - Memórias específicas a verificar (nil = todas)

```elixir
{:ok, result} = VivaBridge.Ultra.ewc_penalty(new_embedding)
# Retorna:
# {:ok, %{
#   "penalty" => 0.0234,
#   "details" => %{
#     "total_memories_checked" => 15,
#     "top_contributions" => [
#       %{"memory_id" => "mem_xyz", "penalty" => 0.012, "score" => 0.9},
#       ...
#     ]
#   }
# }}
```

### `ewc_stats/0`
Obtém estatísticas do gerenciador EWC.

```elixir
{:ok, stats} = VivaBridge.Ultra.ewc_stats()
# Retorna:
# {:ok, %{
#   "protected_count" => 42,
#   "avg_consolidation_score" => 0.82,
#   "max_consolidation_score" => 0.98,
#   "total_fisher_mean" => 0.45,
#   "lambda_ewc" => 0.4
# }}
```

### `ewc_decay/0`
Aplica decaimento de Fisher para permitir alguma plasticidade para memórias antigas.

Deve ser chamado periodicamente (ex: durante ciclos de sono/sonho).

```elixir
:ok = VivaBridge.Ultra.ewc_decay()
```

---

## Mamba-2 (Processamento Temporal de Memória)

Implementa processamento de sequências em tempo linear O(n) para histórico de memória usando Modelos de Espaço de Estados (SSM). Alternativa à atenção Transformer (O(n^2)).

### Benefícios Principais
- **Complexidade linear**: Pode processar 100+ memórias sem explosão de VRAM
- **Memória implícita**: Estado oculto captura padrões temporais
- **Inferência eficiente**: Passagem única, sem cache KV

### Arquitetura
```
Embeddings de memória [t-100:t] -> Mamba-2 -> contexto[60] -> Cortex
```

### Configuração
| Parâmetro | Padrão | Descrição |
|-----------|--------|-----------|
| `d_model` | 384 | Dimensão de entrada (MiniLM) |
| `d_state` | 64 | Dimensão do estado SSM |
| `n_layers` | 2 | Número de camadas Mamba |
| `output_dim` | 60 | Dimensão do vetor de contexto |
| `max_seq_len` | 128 | Comprimento máximo da sequência |

### `init_mamba/3`
Inicializa o processador temporal Mamba.

**Parâmetros:**
- `d_model` - Dimensão do embedding de entrada (padrão: 384)
- `n_layers` - Número de camadas Mamba (padrão: 2)
- `output_dim` - Dimensão do contexto de saída (padrão: 60)

```elixir
{:ok, %{"success" => true}} = VivaBridge.Ultra.init_mamba()
# Com config customizada:
{:ok, %{"success" => true}} = VivaBridge.Ultra.init_mamba(384, 4, 128)
```

### `process_sequence/2`
Processa uma sequência de embeddings de memória através do Mamba.

Recebe uma lista de embeddings de memória e retorna um vetor de contexto compacto capturando padrões temporais.

**Parâmetros:**
- `embeddings` - Lista de vetores de embedding `[[e1], [e2], ...]`
- `timestamps` - Lista opcional de timestamps para ordenação temporal

```elixir
embeddings = [
  [0.1, -0.2, ...],  # Memória em t-2
  [0.3, 0.1, ...],   # Memória em t-1
  [0.2, 0.0, ...]    # Memória em t
]

{:ok, result} = VivaBridge.Ultra.process_sequence(embeddings)
# Retorna:
# {:ok, %{
#   "context" => [0.5, -0.1, ...],  # vetor de contexto 60-dim
#   "metadata" => %{
#     "seq_len" => 3,
#     "d_model" => 384,
#     "output_dim" => 60,
#     "has_timestamps" => false
#   }
# }}
```

### `mamba_stats/0`
Obtém estatísticas do processador Mamba.

```elixir
{:ok, stats} = VivaBridge.Ultra.mamba_stats()
# Retorna:
# {:ok, %{
#   "available" => true,
#   "d_model" => 384,
#   "n_layers" => 2,
#   "sequences_processed" => 150
# }}
```

**Nota:** Se `mamba-ssm` não estiver instalado, um fallback usando média ponderada exponencial é usado automaticamente.

---

## DoRA (Fine-Tuning com Decomposição de Pesos)

Implementa Adaptação de Baixo Rank com Decomposição de Pesos (DoRA) para fine-tuning do modelo de embedding MiniLM no espaço semântico emocional da VIVA (Liu et al., 2024).

### Conceitos-Chave
- **DoRA = LoRA + Decomposição de Pesos**: Decompõe pesos em componentes de magnitude e direção
- **Treinamento mais estável** que LoRA vanilla
- **Melhor preservação** de features pré-treinadas
- **~9% parâmetros treináveis** (2M / 22M)

### Casos de Uso
- Adaptar embeddings MiniLM ao vocabulário emocional da VIVA
- Aprendizado contrastivo: emoções similares -> embeddings similares

### Configuração
| Parâmetro | Padrão | Descrição |
|-----------|--------|-----------|
| `model_name` | `all-MiniLM-L6-v2` | Modelo base |
| `r` | 8 | Rank do LoRA |
| `lora_alpha` | 16 | Fator de escala LoRA |
| `lora_dropout` | 0.1 | Dropout para camadas LoRA |
| `use_dora` | true | Habilitar decomposição de pesos |
| `learning_rate` | 2e-4 | Taxa de aprendizado |
| `temperature` | 0.07 | Temperatura InfoNCE |

### `dora_setup/0`
Configura o fine-tuner DoRA e inicializa o modelo com adaptadores.

```elixir
{:ok, %{"success" => true}} = VivaBridge.Ultra.dora_setup()
```

### `dora_train/1`
Treina o modelo com amostras emocionais usando aprendizado contrastivo.

**Parâmetros:**
- `samples` - Lista de amostras de treinamento, cada uma com:
  - `text` - Texto de entrada
  - `pad` - Estado emocional PAD `[pleasure, arousal, dominance]`
  - `label` - Label categórico opcional

```elixir
samples = [
  %{text: "Estou tao feliz hoje!", pad: [0.8, 0.6, 0.4]},
  %{text: "Isso e frustrante", pad: [-0.5, 0.7, -0.3]},
  %{text: "Manha tranquila", pad: [0.4, -0.2, 0.3], label: "calmo"}
]

{:ok, result} = VivaBridge.Ultra.dora_train(samples)
# Retorna:
# {:ok, %{
#   "epochs" => 3,
#   "final_loss" => 0.234,
#   "best_loss" => 0.198,
#   "total_steps" => 150
# }}
```

### `dora_encode/1`
Codifica textos usando o modelo fine-tuned.

**Parâmetros:**
- `texts` - Lista de textos a codificar

```elixir
{:ok, result} = VivaBridge.Ultra.dora_encode(["Estou feliz", "Estou triste"])
# Retorna:
# {:ok, %{
#   "embeddings" => [
#     [0.12, -0.34, ...],  # 384 dims
#     [0.45, 0.23, ...]
#   ]
# }}
```

### `dora_save/1`
Salva pesos do adaptador DoRA em disco.

**Parâmetros:**
- `path` - Caminho do diretório para salvar pesos

```elixir
{:ok, %{"success" => true}} = VivaBridge.Ultra.dora_save("/caminho/para/checkpoints")
```

### `dora_load/1`
Carrega pesos do adaptador DoRA do disco.

**Parâmetros:**
- `path` - Caminho do diretório contendo pesos salvos

```elixir
{:ok, %{"success" => true}} = VivaBridge.Ultra.dora_load("/caminho/para/checkpoints")
```

### `dora_stats/0`
Obtém estatísticas do fine-tuning DoRA.

```elixir
{:ok, stats} = VivaBridge.Ultra.dora_stats()
# Retorna:
# {:ok, %{
#   "model" => "sentence-transformers/all-MiniLM-L6-v2",
#   "use_dora" => true,
#   "rank" => 8,
#   "alpha" => 16,
#   "training" => %{
#     "epochs_completed" => 3,
#     "total_steps" => 150,
#     "best_loss" => 0.198
#   },
#   "model_initialized" => true
# }}
```

---

## Dependências

### Obrigatórias
- **Python 3.9+**
- **sentence-transformers** - Embeddings
- **torch** - Backend PyTorch
- **torch-geometric** - Redes neurais de grafos CogGNN
- **numpy** - Operações numéricas

### Opcionais (Recursos Avançados)
| Pacote | Recurso | Instalação |
|--------|---------|------------|
| `mamba-ssm>=2.0.0` | Processamento temporal Mamba-2 | `pip install mamba-ssm causal-conv1d>=1.2.0` |
| `peft>=0.10.0` | Fine-tuning DoRA | `pip install peft` |

**Nota:** Sem os pacotes opcionais, implementações fallback são usadas automaticamente.

---

## Referências

- **ULTRA**: arXiv:2310.04562 - Raciocínio em Grafos de Conhecimento
- **NeuCFlow**: arXiv:1905.13049 - Arquitetura de Circuitos Neurais
- **EWC**: Kirkpatrick et al. 2017 - Superando esquecimento catastrófico
- **Mamba-2**: Gu & Dao, 2024 - Modelagem de Sequências em Tempo Linear
- **DoRA**: Liu et al., 2024 - Adaptação de Baixo Rank com Decomposição de Pesos
- **LoRA**: Hu et al., 2021 - Adaptação de Baixo Rank para LLMs
