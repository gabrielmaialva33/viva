# Workspace - O Teatro da Consciência

> **Arquivo do Elixir.** Esta página descreve a primeira versão da VIVA, escrita em Elixir. Esse código não está mais no repositório. Hoje nada substitui este módulo. Veja na [Arquitetura](../overview.md) como ela funciona hoje.

> *"Consciência não é um lugar - é uma competição."*

## Visão Geral

O módulo Workspace implementa a **Teoria do Espaço de Trabalho Global** (Baars, 1988), uma arquitetura cognitiva em que vários processos especializados disputam o acesso a um "espaço de trabalho global" compartilhado que transmite informações para todo o sistema.

Na VIVA, os pensamentos (chamados de **sementes de pensamento**) competem pela atenção consciente. O vencedor ganha acesso ao "palco" e é transmitido para todos os subsistemas (Voice, Agency, Motor etc.).

---

## Conceito

### Teoria do Espaço de Trabalho Global (GWT)

O cérebro não é um processador único unificado. Em vez disso, consiste em muitos módulos especializados que operam em paralelo:
- Processamento visual
- Compreensão de linguagem
- Avaliação emocional
- Planejamento motor

Esses módulos competem por acesso a um **espaço de trabalho de capacidade limitada**. Quando um pensamento "vence" a competição:
1. Ele ganha acesso ao espaço de trabalho global (torna-se consciente)
2. É transmitido para TODOS os outros módulos
3. Outros módulos podem então reagir ou integrar essa informação

### Sementes de pensamento

Uma **semente de pensamento** é uma unidade atômica de consciência potencial. No modelo inspirado em Hofstadter & Mitchell (2024), as sementes:

- **São plantadas** por várias fontes (Cortex, Memory, Body, Senses)
- **Competem** com base na saliência (importância)
- **Decaem** se não forem reforçadas
- **Morrem** se a saliência cair abaixo do limiar

Pense nas sementes como "candidatas à consciência" - apenas a mais saliente sobrevive para alcançar a percepção consciente.

### Metáfora da Competição

```mermaid
flowchart LR
    subgraph Seeds ["Sementes Competindo"]
        A[seed_A<br/>saliência: 0.8]
        B[seed_B<br/>saliência: 0.3]
        C[seed_C<br/>saliência: 0.6]
    end

    subgraph Competition ["A vencedora leva tudo"]
        W[VENCEDORA<br/>seed_A]
    end

    subgraph Broadcast ["Transmissão"]
        Voice[Voz]
        Agency[Agência]
        Motor[Motor]
    end

    A --> W
    B -.->|perde| W
    C -.->|perde| W

    W --> Voice
    W --> Agency
    W --> Motor

    style W fill:#4B275F,stroke:#fff,color:#fff
```

### Integração com CogGNN

O Workspace pode usar **CogGNN** (Rede Neural de Grafos Cognitiva) do serviço ULTRA para calcular impulsos de saliência baseados em atenção. Isso fornece pontuação de importância fundamentada em redes neurais:

- CogGNN propaga contexto emocional através de um grafo de conhecimento
- Retorna pontuações de atenção para os conceitos
- Alta atenção = semente mais saliente

---

## Arquitetura

### Estrutura de Estado

```elixir
%{
  seeds: [%Seed{}, ...],   # Sementes ativas competindo
  focus: %Seed{} | nil,    # Foco consciente atual (vencedor)
  history: [%Seed{}, ...]  # Últimos 10 focos conscientes
}
```

### Estrutura da Semente

```elixir
defmodule Seed do
  defstruct [
    :id,           # Identificador único (timestamp + inteiro)
    :content,      # O conteúdo (String ou Map)
    :source,       # Origem: :liquid | :ultra | :memory | :sensory
    :salience,     # Importância: 0.0 - 1.0
    :emotion,      # Estado PAD associado (opcional)
    :created_at    # Timestamp em milissegundos
  ]
end
```

### Campos da Semente Explicados

| Campo | Tipo | Descrição |
|-------|------|-----------|
| `id` | String | `"#{timestamp}-#{unique_int}"` para unicidade |
| `content` | String ou Map | O conteúdo real do pensamento |
| `source` | Atom | De onde a semente originou |
| `salience` | Float | 0.0 (irrelevante) a 1.0 (crítico) |
| `emotion` | Map ou nil | Estado PAD `%{pleasure: _, arousal: _, dominance: _}` |
| `created_at` | Integer | `System.os_time(:millisecond)` |

### Tipos de Fonte

| Fonte | Origem | Exemplo |
|-------|--------|---------|
| `:liquid` | Cortex LNN | Saída de dinâmicas emocionais |
| `:ultra` | ULTRA KG | Inferência do grafo de conhecimento |
| `:memory` | Recuperação Qdrant | Memória episódica recuperada |
| `:sensory` | Corpo/interocepção | Sensação do hardware |

---

## Algoritmo de Competição

A competição executa a cada **100ms** (10Hz - frequência de onda alfa).

### Ciclo de Competição

```mermaid
flowchart TB
    subgraph Cycle ["Ciclo de Competição (100ms)"]
        direction TB
        Start([Tick]) --> Decay[1. DECAIMENTO<br/>saliência -= 5%]
        Decay --> Filter[2. FILTRAR<br/>remover se sal < 0.1]
        Filter --> Compete[3. COMPETIR<br/>max_by saliência]
        Compete --> Check{A vencedora mudou?}
        Check -->|Sim| Broadcast[4. TRANSMITIR<br/>PubSub]
        Check -->|Não| End([Próximo Tick])
        Broadcast --> History[5. ATUALIZAR HISTÓRICO<br/>manter últimos 10]
        History --> End
    end

    style Cycle fill:#4B275F,stroke:#fff,color:#fff
```

### 1. Fase de Decaimento

Todas as sementes perdem saliência ao longo do tempo (simula esquecimento):

```elixir
defp decay_seeds(state) do
  decay_rate = 0.05  # 5% por tick

  state.seeds
  |> Enum.map(fn s -> %{s | salience: s.salience - decay_rate} end)
  |> Enum.filter(fn s -> s.salience > 0.1 end)  # Elimina sementes fracas
end
```

**Parâmetros principais:**
- `decay_rate = 0.05` - 5% de perda de saliência por tick
- Limiar de eliminação = 0.1 - Sementes abaixo disso são removidas

**Implicações:**
- Uma semente com saliência 1.0 sobrevive ~18 ticks (1.8 segundos) sem reforço
- Uma semente com saliência 0.5 sobrevive ~8 ticks (0.8 segundos)
- Reforço contínuo é necessário para pensamentos persistentes

### 2. Fase de competição (a vencedora leva tudo)

A semente com maior saliência vence:

```elixir
defp compete(state) do
  if Enum.empty?(state.seeds) do
    %{state | focus: nil}
  else
    winner = Enum.max_by(state.seeds, & &1.salience)
    %{state | focus: winner}
  end
end
```

**Implementação atual:** A vencedora leva tudo (WTA)

**Melhoria futura:** Seleção softmax para atenção probabilística

### 3. Fase de Transmissão

Se a vencedora mudou, o módulo a transmite via PubSub:

```elixir
defp broadcast_focus(state) do
  if state.focus && state.focus != List.first(state.history) do
    # Novo pensamento entrou na consciência!
    Phoenix.PubSub.broadcast(
      Viva.PubSub,
      "consciousness:stream",
      {:focus, state.focus}
    )

    # Mantém histórico dos últimos 10 focos
    %{state | history: [state.focus | state.history] |> Enum.take(10)}
  else
    state
  end
end
```

**Canal PubSub:** `"consciousness:stream"`
**Formato da mensagem:** `{:focus, %Seed{}}`

---

## Máquina de Estados

```mermaid
stateDiagram-v2
    direction TB

    [*] --> Empty: init

    state "Vazio" as Empty
    Empty: Sem sementes
    state "Em disputa" as Competing
    Competing: sementes > 0
    state "Decaimento" as Decay
    Decay: saliência -= 5%
    state "Competição" as Compete
    Compete: max_by saliência
    state "Transmissão" as Broadcast
    Broadcast: notificar via PubSub

    Empty --> Competing: sow()
    Competing --> Decay: tick (100ms)
    Decay --> Compete: filter(sal > 0.1)
    Compete --> Broadcast: nova vencedora?
    Broadcast --> Competing: continuar
    Compete --> Competing: mesma vencedora

    Competing --> Empty: todas as sementes foram eliminadas

    note right of Decay: As sementes perdem 5% de saliência por tick
    note right of Compete: Vence a semente de maior saliência
```

---

## Referência da API

### `sow/4` - Plantar uma semente de pensamento

Planta uma nova semente no espaço de trabalho.

```elixir
@spec sow(content, source, salience, emotion) :: :ok
  when content: String.t() | map(),
       source: :liquid | :ultra | :memory | :sensory,
       salience: float(),
       emotion: map() | nil

VivaCore.Consciousness.Workspace.sow(content, source, salience, emotion \\ nil)
```

**Parâmetros:**

| Parâmetro | Tipo | Faixa | Descrição |
|-----------|------|-------|-----------|
| `content` | String/Map | - | O conteúdo do pensamento |
| `source` | Atom | Ver tipos de fonte | Origem do pensamento |
| `salience` | Float | 0.0 - 1.0 | Importância inicial (máximo de 1.0) |
| `emotion` | Map/nil | Faixa PAD | Contexto emocional opcional |

**Exemplo:**

```elixir
# Entrada sensorial de alta prioridade
VivaCore.Consciousness.Workspace.sow(
  "Temperatura da CPU critica: 95C",
  :sensory,
  0.9,
  %{pleasure: -0.5, arousal: 0.8, dominance: -0.3}
)

# Recuperação de memória
VivaCore.Consciousness.Workspace.sow(
  %{text: "Evento similar ocorreu semana passada", memory_id: "mem_123"},
  :memory,
  0.6,
  nil
)
```

---

### `sow_with_gnn/4` - Plantar com Impulso CogGNN

Planta uma semente com impulso de saliência baseado em atenção neural do CogGNN.

```elixir
@spec sow_with_gnn(content, source, base_salience, pad) :: :ok
  when content: String.t() | map(),
       source: atom(),
       base_salience: float(),
       pad: %{pleasure: float(), arousal: float(), dominance: float()}

VivaCore.Consciousness.Workspace.sow_with_gnn(content, source, base_salience, pad)
```

**Como funciona:**

```mermaid
flowchart LR
    Content[Conteúdo] --> Embed[Vetorização]
    Embed --> GNN[CogGNN]
    PAD[Contexto PAD] --> GNN
    GNN --> Score[Pontuação de atenção]
    Score --> Boost[saliência + score * 0.3]
    Base[Saliência Base] --> Boost
    Boost --> Final[Saliência Final]

    style GNN fill:#4B275F,stroke:#fff,color:#fff
```

1. O conteúdo é convertido em texto para a vetorização
2. A CogGNN propaga a informação pelo grafo de conhecimento com o contexto PAD
3. Retorna a pontuação de atenção (0.0 - 1.0)
4. Saliência final = `base_salience + attention_score * 0.3`

**Cálculo do impulso:**

```elixir
# Máximo 30% de impulso da atenção GNN
final_salience = min(1.0, base_salience + gnn_boost * 0.3)
```

**Exemplo:**

```elixir
# Deixa CogGNN decidir importância baseado no contexto emocional
VivaCore.Consciousness.Workspace.sow_with_gnn(
  "Usuario mencionou 'prazo'",
  :sensory,
  0.5,  # Saliência base
  %{pleasure: -0.2, arousal: 0.4, dominance: 0.0}  # Estado emocional atual
)
# Se GNN retorna atenção 0.8, saliência final = 0.5 + 0.8*0.3 = 0.74
```

**Alternativa em caso de falha:** Se o serviço ULTRA estiver indisponível, retorna um impulso de 0.0 sem interromper o processo.

---

### `current_focus/0` - Obter Foco Consciente

Recupera a semente vencedora atual.

```elixir
@spec current_focus() :: %Seed{} | nil

VivaCore.Consciousness.Workspace.current_focus()
```

**Retorna:**
- `%Seed{}` - O foco consciente atual
- `nil` - Nenhuma semente em disputa (espaço de trabalho vazio)

**Exemplo:**

```elixir
case VivaCore.Consciousness.Workspace.current_focus() do
  nil ->
    IO.puts("Mente esta vazia")

  %{content: content, source: source, salience: sal} ->
    IO.puts("Focado em: #{inspect(content)} de #{source} (saliência: #{sal})")
end
```

---

## Integração

### Entradas (fontes)

Sementes podem ser plantadas de múltiplas fontes:

```mermaid
flowchart TB
    subgraph Sources ["Fontes de Sementes"]
        Cortex[Cortex LNN] -->|sow :liquid| WS
        Ultra[ULTRA KG] -->|sow :ultra| WS
        Memory[Memória no Qdrant] -->|sow :memory| WS
        Body[Corpo/Sentidos] -->|sow :sensory| WS
    end

    WS[Espaço de trabalho]

    subgraph Consumers ["Consumidores de Transmissão"]
        WS -->|consciousness:stream| Voice[Voz]
        WS -->|consciousness:stream| Agency[Agência]
        WS -->|consciousness:stream| Dreamer[Sonhos]
    end

    style WS fill:#4B275F,stroke:#fff,color:#fff
```

### Saídas (consumidores)

Quando uma semente vence, é transmitida para:

```elixir
# Inscrever-se no stream de consciência
Phoenix.PubSub.subscribe(Viva.PubSub, "consciousness:stream")

# Tratar no GenServer
def handle_info({:focus, seed}, state) do
  # Reagir ao novo foco consciente
  {:noreply, state}
end
```

**Consumidores atuais:**
- **Voice** - Pode disparar vocalização de proto-linguagem
- **Agency** - Pode disparar ação homeostática
- **Dreamer** - Pode influenciar pontos focais de reflexão

### Integração CogGNN (ULTRA)

A função `sow_with_gnn/4` consulta o serviço ULTRA:

```elixir
defp compute_gnn_salience_boost(content, pad) do
  case VivaBridge.Ultra.propagate(content_str, pad) do
    {:ok, %{"attention_scores" => [score | _]}} ->
      score  # Usa score de atenção principal

    {:error, _reason} ->
      0.0    # Fallback gracioso
  end
end
```

---

## Exemplos de Uso

### Uso Básico

```elixir
alias VivaCore.Consciousness.Workspace

# Plantar múltiplas sementes competindo
Workspace.sow("Usuario disse ola", :sensory, 0.6)
Workspace.sow("Memoria: ultima conversa foi positiva", :memory, 0.4)
Workspace.sow("Cortex: humor esta neutro", :liquid, 0.3)

# Após ciclo de competição (100ms)
Workspace.current_focus()
# => %Seed{content: "Usuário disse olá", source: :sensory, salience: 0.55, ...}
```

### Com Contexto Emocional

```elixir
# Situação de alta excitação - ameaça detectada
threat_emotion = %{pleasure: -0.3, arousal: 0.8, dominance: -0.2}

Workspace.sow(
  "Corrupcao de memoria detectada no setor 7",
  :sensory,
  0.85,
  threat_emotion
)

# Esta semente provavelmente vencerá e será transmitida
```

### Usando CogGNN para Saliência Inteligente

```elixir
# Deixa rede neural decidir importância
current_pad = VivaCore.Emotional.get_state()

Workspace.sow_with_gnn(
  "Padrao corresponde a falha de sistema anterior",
  :memory,
  0.5,  # Importância base moderada
  current_pad
)
# GNN pode impulsionar significativamente se emocionalmente relevante
```

### Assinatura do fluxo de consciência

```elixir
defmodule MyConsumer do
  use GenServer

  def init(_) do
    Phoenix.PubSub.subscribe(Viva.PubSub, "consciousness:stream")
    {:ok, %{}}
  end

  def handle_info({:focus, seed}, state) do
    IO.puts("[Consciente] #{seed.source}: #{inspect(seed.content)}")
    {:noreply, state}
  end
end
```

### Monitorando Competição

```elixir
# Verificar do que VIVA está consciente atualmente
iex> VivaCore.Consciousness.Workspace.current_focus()
%VivaCore.Consciousness.Workspace.Seed{
  id: "1705312800000-42",
  content: "Carga da CPU aumentando",
  source: :sensory,
  salience: 0.72,
  emotion: %{pleasure: -0.1, arousal: 0.3, dominance: 0.0},
  created_at: 1705312800000
}
```

---

## Configuração

### Parâmetros de Tempo

| Parâmetro | Valor | Descrição |
|-----------|-------|-----------|
| Intervalo de tick | 100ms | Ciclo de competição (onda alfa 10Hz) |
| Taxa de decaimento | 0.05 | Perda de saliência por tick |
| Limiar de eliminação | 0.1 | Saliência mínima para sobreviver |
| Limite de impulso GNN | 0.3 | Impulso máximo da atenção (30%) |
| Tamanho do histórico | 10 | Focos recentes mantidos em memória |

### Diretrizes de Ajuste

**Para troca de atenção mais rápida:**
- Aumentar `decay_rate` (ex: 0.10)
- Sementes morrem mais rápido, novas entradas vencem mais facilmente

**Para foco mais estável:**
- Diminuir `decay_rate` (ex: 0.02)
- A vencedora permanece por mais tempo

**Para mais influência neural:**
- Aumentar limite de impulso GNN (ex: 0.5)
- CogGNN tem mais influência na saliência

---

## Fundamentação Teórica

### Teoria do Espaço de Trabalho Global (Baars, 1988)

GWT propõe que a consciência surge de um "espaço de trabalho global" que:
1. Recebe entrada de muitos processadores especializados
2. Seleciona a informação mais importante/urgente
3. Transmite para todo o sistema para integração

**Ideia central:** A consciência não depende de um "módulo consciente", mas da arquitetura do fluxo de informação.

### Sementes de pensamento (Hofstadter & Mitchell, 2024)

O conceito de "sementes de pensamento" amplia a GWT com:
- Sementes como unidades de pensamento probabilísticas
- Competição baseada em ressonância com contexto atual
- Decaimento simulando limitações da memória de trabalho

### Onda Alfa 10Hz

A taxa de tick de 100ms é inspirada por:
- Oscilações alfa humanas (8-12 Hz)
- Associadas com atenção e consciência
- A "taxa de amostragem" da percepção consciente

---

## Referências

- Baars, B. J. (1988). "A Cognitive Theory of Consciousness."
- Dehaene, S. (2014). "Consciousness and the Brain."
- Hofstadter, D. & Mitchell, M. (2024). "Thoughtseeds: Emergent Attention in Neural Architectures."
- Hasani, R., et al. (2021). "Liquid Time-constant Networks."
