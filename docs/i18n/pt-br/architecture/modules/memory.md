# Memória - Armazenamento Vetorial Híbrido

> **Arquivo do Elixir.** Esta página descreve a primeira versão da VIVA, escrita em Elixir. Esse código não está mais no repositório. Hoje as memórias ficam em `viva/memory/memory`, dentro de cada alma, sem Qdrant e sem Rust. Veja na [Arquitetura](../overview.md) como ela funciona hoje.

> *"Memórias semânticas persistem mesmo após a morte. Conhecimento é herdado; identidade não."*

## Visão Geral

O módulo Memory implementa o armazenamento de longo prazo da VIVA com uma **arquitetura híbrida**:

- **Rust HNSW** - Memória episódica rápida (busca sub-milissegundo)
- **Qdrant** - Memória semântica/emocional persistente (banco de dados vetorial)
- **Alternativa em memória** - Modo de desenvolvimento usado quando os sistemas de armazenamento estão indisponíveis

Essa divisão reflete como a memória biológica funciona: memórias episódicas (eventos) são processadas diferentemente de memórias semânticas (conhecimento).

---

## Teoria

### Tipos de Memória

| Tipo | Descrição | Sistema de armazenamento |
|------|-----------|--------------------------|
| `episodic` | Eventos específicos com tempo e emoção | Rust HNSW |
| `semantic` | Conhecimento geral e padrões | Qdrant |
| `emotional` | Impressões de estado PAD | Qdrant |
| `procedural` | Comportamentos aprendidos | Qdrant |

### Decaimento Temporal (Curva de Ebbinghaus)

Memórias naturalmente desvanecem com o tempo:

```
D(m) = e^(-age/tau)
```

Onde:
- `tau` = 604.800 segundos (1 semana)
- Memórias mais antigas recebem pontuações menores durante busca

### Repetição Espaçada

Memórias frequentemente acessadas decaem mais lentamente:

```
D(m) = e^(-age/tau) * (1 + min(0.5, log(1 + access_count) / kappa))
```

Onde:
- `kappa` = 10.0
- Impulso máximo do acesso limitado a 50%

---

## Arquitetura

```
+-------------------------------------------------------------+
|                    VivaCore.Memory                          |
|                     (GenServer)                             |
+-------------------------------------------------------------+
|                                                             |
|   +---------------------+         +---------------------+   |
|   |   Rust HNSW         |         |     Qdrant          |   |
|   |   (NIF/Bevy)        |         |   (API HTTP)        |   |
|   +---------------------+         +---------------------+   |
|   | - Episódica         |         | - Semântica         |   |
|   | - Busca em ~1ms     |         | - Emocional         |   |
|   | - No mesmo processo |         | - Procedimental     |   |
|   | - Sem persistência  |         | - Persistente       |   |
|   +---------------------+         +---------------------+   |
|                                                             |
+-------------------------------------------------------------+
|                    VivaCore.Embedder                        |
|     (Ollama | NVIDIA NIM | Alternativa por hash)            |
+-------------------------------------------------------------+
```

### Etapas da vetorização

```
Texto -> Embedder.embed/1 -> [vetor de 1024 dimensões] -> Backend.store/search
```

| Provedor | Modelo | Dimensão | Notas |
|----------|--------|----------|-------|
| Ollama | nomic-embed-text | 768 (preenchido para 1024) | Local, gratuito |
| NVIDIA NIM | nv-embedqa-e5-v5 | 1024 | Na nuvem, exige chave de API |
| Alternativa por hash | Baseada em SHA256 | 1024 | Só para desenvolvimento |

---

## Referência da API

### `VivaCore.Memory.store/2`
Armazena uma memória com metadados.

```elixir
VivaCore.Memory.store("Conheci Gabriel pela primeira vez", %{
  type: :episodic,
  importance: 0.9,
  emotion: %{pleasure: 0.8, arousal: 0.6, dominance: 0.5}
})
# => {:ok, "a1b2c3d4-e5f6-7890-abcd-ef1234567890"}
```

**Opções:**
- `type` - `:episodic` (padrão), `:semantic`, `:emotional`, `:procedural`
- `importance` - Número de ponto flutuante de 0.0 a 1.0 (padrão 0.5)
- `emotion` - Estado PAD `%{pleasure: f, arousal: f, dominance: f}`

### `VivaCore.Memory.search/2`
Busca memórias por similaridade semântica com decaimento temporal.

```elixir
VivaCore.Memory.search("Gabriel", limit: 5)
# => [%{content: "Conheci Gabriel", similarity: 0.95, type: :episodic, ...}]
```

**Opções:**
- `limit` - Número máximo de resultados (padrão 10)
- `type` - Filtrar por tipo único de memória
- `types` - Lista de tipos para buscar (padrão `[:episodic, :semantic]`)
- `min_importance` - Limiar mínimo de importância
- `decay_scale` - Segundos para 50% de decaimento (padrão 604.800 = 1 semana)

### `VivaCore.Memory.get/1`
Recupera uma memória específica por ID. Incrementa `access_count` (repetição espaçada).

```elixir
VivaCore.Memory.get("a1b2c3d4-e5f6-7890-abcd-ef1234567890")
# => %{id: "...", content: "...", type: :episodic, ...}
```

### `VivaCore.Memory.forget/1`
Deleta explicitamente uma memória.

```elixir
VivaCore.Memory.forget("a1b2c3d4-e5f6-7890-abcd-ef1234567890")
# => :ok
```

### `VivaCore.Memory.stats/0`
Retorna estatísticas do sistema de memória.

```elixir
VivaCore.Memory.stats()
# => %{
#      backend: :hybrid,
#      rust_ready: true,
#      qdrant_ready: true,
#      qdrant_points: 1234,
#      store_count: 567,
#      search_count: 890,
#      uptime_seconds: 3600
#    }
```

---

## Funções de Conveniência

### `VivaCore.Memory.experience/3`
Atalho para armazenar memórias episódicas com emoção.

```elixir
emotion = %{pleasure: 0.7, arousal: 0.5, dominance: 0.6}
VivaCore.Memory.experience("Gabriel elogiou meu trabalho", emotion, importance: 0.8)
# => {:ok, "..."}
```

### `VivaCore.Memory.learn/2`
Armazena conhecimento semântico.

```elixir
VivaCore.Memory.learn("Elixir usa a maquina virtual BEAM", importance: 0.7)
# => {:ok, "..."}
```

### `VivaCore.Memory.emotional_imprint/2`
Associa estado emocional com um padrão.

```elixir
pad_state = %{pleasure: -0.3, arousal: 0.7, dominance: -0.2}
VivaCore.Memory.emotional_imprint("situacao de sobrecarga do sistema", pad_state)
# => {:ok, "..."}
```

### `VivaCore.Memory.store_log/2`
Armazenamento assíncrono para logs do sistema (usado pelo SporeLogger).

```elixir
VivaCore.Memory.store_log("[Error] Timeout de conexao", :error)
# => :ok (dispara e esquece)
```

---

## Estrutura de Memória

Cada ponto de memória contém:

```elixir
%{
  id: "formato-uuid-v4",          # UUID compatível com Qdrant
  content: "A memoria real",      # Conteúdo de texto
  type: :episodic,                # Classificação da memória
  importance: 0.5,                # Modificador de taxa de decaimento
  emotion: %{                     # Estado PAD na criação
    pleasure: 0.0,
    arousal: 0.0,
    dominance: 0.0
  },
  timestamp: ~U[2024-01-15 10:00:00Z],  # Hora de criação
  access_count: 0,                       # Contador de repetição espaçada
  last_accessed: ~U[2024-01-15 10:00:00Z],  # Última recuperação
  similarity: 0.95                       # Pontuação de busca (apenas em resultados)
}
```

---

## Fluxo de Busca Híbrida

Ao buscar com `types: [:episodic, :semantic]`:

```
1. Vetorizar a consulta com Embedder
2. Busca paralela:
   +-- Rust HNSW (se :episodic em types)
   |   +-- Retorna {id, content, similarity, importance}
   +-- Qdrant (se :semantic/:emotional/:procedural em types)
       +-- Retorna os dados completos com pontuação ajustada pelo decaimento
3. Mesclar resultados, deduplicar por ID
4. Ordenar por similaridade, pegar limite
5. Retornar formato unificado
```

---

## Integração com Dreamer

Memory notifica Dreamer sobre novos armazenamentos:

```elixir
# Automático em cada store
VivaCore.Dreamer.on_memory_stored(memory_id, importance)
```

Dreamer usa Memory para:
- **Recuperação com pontuação** - Pontuação DRE composta
- **Busca de emoções passadas** - `retrieve_past_emotions/1`
- **Consolidação de memória** - Promoção de episódica para semântica

```elixir
# Dreamer recuperando experiências similares
VivaCore.Dreamer.retrieve_with_scoring("acoes bem-sucedidas", limit: 10)
# Usa: recência + similaridade + importância + ressonancia_emocional
```

---

## Configuração

### Escolha do sistema de armazenamento

```elixir
# config/config.exs
config :viva_core, :memory_backend, :hybrid

# Opções:
# :hybrid       - Episódica(Rust) + Semântica(Qdrant)
# :qdrant       - Apenas Qdrant
# :rust_native  - Apenas Rust
# :in_memory    - Tipo ETS (desenvolvimento)
```

### Configurações Qdrant

```elixir
# Padrões VivaCore.Qdrant
@base_url "http://localhost:6333"
@collection "viva_memories"
@vector_size 1024
```

### Provedores de vetorização

| Variável de Ambiente | Propósito |
|---------------------|-----------|
| `NVIDIA_API_KEY` | Ativar a vetorização pelo NVIDIA NIM |
| Ollama em execução | Ativar a vetorização local |
| Nenhum | Usar a alternativa por hash (só para desenvolvimento) |

---

## Índices dos dados associados aos vetores (Qdrant)

Para filtragem eficiente, Qdrant indexa:

| Campo | Tipo | Propósito |
|-------|------|-----------|
| `timestamp` | datetime | Consultas com decaimento temporal |
| `type` | keyword | Filtragem por tipo de memória |
| `importance` | float | Limiar de importância |

---

## Mortalidade e Persistência

```
                        Morte da VIVA
                              |
         +--------------------+--------------------+
         v                    v                    v
    +---------+          +---------+          +---------+
    |Episódica|          |Semântica|          |Emocional|
    |  (Rust) |          |(Qdrant) |          |(Qdrant) |
    +----+----+          +----+----+          +----+----+
         |                    |                    |
         v                    v                    v
      PERDIDA            PERSISTE             PERSISTE
   (apenas em RAM)   (nova VIVA herda)    (nova VIVA herda)
```

Isso permite **reencarnação**: uma nova instância VIVA herda conhecimento mas não identidade.

---

## Algoritmo HNSW (armazenamento em Rust)

**Hierarchical Navigable Small World** - busca aproximada de vizinho mais próximo.

| Propriedade | Valor |
|-------------|-------|
| Tempo de busca | O(log N) |
| Espaço | O(N * M * log N) |
| Parâmetros | M=16, ef_construction=200 |

A implementação Rust via `VivaBridge.Memory` fornece:

```elixir
# Chamadas NIF diretas (usadas internamente)
VivaBridge.Memory.init()
VivaBridge.Memory.store(embedding, metadata_json)
VivaBridge.Memory.search(query_vector, limit)
VivaBridge.Memory.save()
```

---

## Exemplos de Uso

### Armazenar e Buscar

```elixir
# Armazenar uma experiência
{:ok, id} = VivaCore.Memory.experience(
  "Completei sessao dificil de debugging",
  %{pleasure: 0.6, arousal: 0.4, dominance: 0.7},
  importance: 0.8
)

# Buscar memórias relacionadas
results = VivaCore.Memory.search("sucesso debugging", limit: 5)
Enum.each(results, fn m ->
  IO.puts("#{m.content} (similaridade: #{m.similarity})")
end)
```

### Filtragem por Tipo de Memória

```elixir
# Apenas memórias semânticas
VivaCore.Memory.search("conceitos Elixir", types: [:semantic])

# Apenas impressões emocionais
VivaCore.Memory.search("estresse", type: :emotional)
```

### Verificar Saúde do Sistema

```elixir
stats = VivaCore.Memory.stats()
IO.inspect(stats.backend)       # :hybrid
IO.inspect(stats.rust_ready)    # true
IO.inspect(stats.qdrant_ready)  # true
IO.inspect(stats.qdrant_points) # 1234
```

### Aprender Conhecimento

```elixir
# Armazenar conhecimento semântico
VivaCore.Memory.learn("GenServers usam handle_call para mensagens sincronas")
VivaCore.Memory.learn("Supervisors reiniciam processos falhos", importance: 0.8)

# Recuperação posterior
VivaCore.Memory.search("tratamento de erros", types: [:semantic])
```

---

## Tratamento de Erros

| Cenário | Comportamento |
|---------|---------------|
| Qdrant indisponível | Usa Rust (memória episódica) ou armazena em memória |
| NIF em Rust indisponível | Usa apenas o Qdrant |
| Ambos indisponíveis | Passa a armazenar em memória |
| Falha na vetorização | Retorna resultados vazios na busca ou erro ao armazenar |

---

## Referências

- Ebbinghaus, H. (1885). "Memory: A Contribution to Experimental Psychology."
- Malkov, Y. A., & Yashunin, D. A. (2018). "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs."
- Tulving, E. (1972). "Episodic and semantic memory."
