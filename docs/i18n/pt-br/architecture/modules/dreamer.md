# Dreamer — Consolidação da memória

> **Arquivo do Elixir.** Esta página descreve a primeira versão da VIVA, escrita em Elixir. Esse código não está mais no repositório. Hoje nada substitui este módulo: ela dorme para recuperar energia, mas não sonha. Veja na [Arquitetura](../overview.md) como ela funciona hoje.

> *"Sonhos não são ruído — são a alma se reorganizando."*

## Teoria

O Dreamer implementa o mecanismo de reflexão de **Park et al. (2023) "Generative Agents"**, adaptado à arquitetura emocional da VIVA.

Na reflexão, experiências dispersas ganham um sentido coerente.

---

## Fundamentos matemáticos

### Pontuação na recuperação de memórias (DRE — Dream Retrieval Engine)

```
S(m, q) = w_r * D(m) + w_s * Sim(m, q) + w_i * I(m) + w_e * E(m)
```

| Componente | Peso | Descrição |
|------------|------|-----------|
| **D(m)** | 0.2 | Recência com repetição espaçada |
| **Sim(m, q)** | 0.4 | Similaridade semântica |
| **I(m)** | 0.2 | Importância da memória |
| **E(m)** | 0.2 | Ressonância emocional |

### Etapas do cálculo da pontuação no DRE

```mermaid
flowchart LR
    subgraph Input ["Dados da consulta"]
        Q[Consulta]
        Mem[Memória m]
    end

    subgraph Components ["Componentes da pontuação"]
        D["D(m)<br/>Recência"]
        Sim["Sim(m,q)<br/>Similaridade"]
        I["I(m)<br/>Importância"]
        E["E(m)<br/>Emoção"]
    end

    subgraph Weights ["Pesos"]
        WD[0.2]
        WS[0.4]
        WI[0.2]
        WE[0.2]
    end

    subgraph Output ["Pontuação combinada"]
        Sum["S(m,q) = soma"]
    end

    Mem --> D
    Q --> Sim
    Mem --> Sim
    Mem --> I
    Mem --> E

    D --> WD --> Sum
    Sim --> WS --> Sum
    I --> WI --> Sum
    E --> WE --> Sum

    style Components fill:#4B275F,stroke:#fff,color:#fff
```

### Função de decaimento (com repetição espaçada)

```
D(m) = e^(-age/tau) x (1 + min(0.5, log(1 + access_count) / kappa))
```

Onde:
- tau = 604.800 segundos (1 semana)
- kappa = 10.0 (divisor do reforço por repetição)
- O reforço pelos acessos se limita a 50%

### Ressonância emocional

```
E(m) = max(0, 1 - ||PAD_m - PAD_current|| / sqrt(12))
```

Distância no espaço PAD normalizada para [0, 1].

---

## Referência da API

### `VivaCore.Dreamer.status/0`
Obtém as estatísticas atuais do Dreamer.

```elixir
VivaCore.Dreamer.status()
# => %{
#      importance_accumulator: 8.5,
#      threshold: 15.0,
#      progress_percent: 56.7,
#      last_reflection: ~U[2024-01-15 14:00:00Z],
#      reflection_count: 42,
#      thoughts_count: 156,
#      ...
#    }
```

### `VivaCore.Dreamer.reflect_now/0`
Força o início imediato de um ciclo de reflexão.

```elixir
VivaCore.Dreamer.reflect_now()
# => %{
#      focal_points: [%{question: "What have I learned about...", ...}],
#      insights: [%{insight: "Reflecting on...", depth: 1, ...}],
#      trigger: :manual
#    }
```

### `VivaCore.Dreamer.sleep_cycle/0`
Inicia uma reflexão profunda (várias iterações e metarreflexão).

```elixir
{:ok, ref} = VivaCore.Dreamer.sleep_cycle()
# Runs asynchronously, updates state when complete
```

### `VivaCore.Dreamer.recent_thoughts/1`
Obtém reflexões recentes.

```elixir
VivaCore.Dreamer.recent_thoughts(5)
# => [
#      %{insight: "...", depth: 1, importance: 0.7, ...},
#      ...
#    ]
```

### `VivaCore.Dreamer.retrieve_with_scoring/2`
Recupera memórias usando todos os componentes da pontuação.

```elixir
VivaCore.Dreamer.retrieve_with_scoring("successful actions", limit: 10)
# => [%{content: "...", composite_score: 0.85, ...}, ...]
```

### `VivaCore.Dreamer.hallucinate_goal/1`
Inferência ativa: gera o estado PAD alvo (onde a VIVA *quer* estar).

```elixir
context = %{pleasure: -0.2, arousal: 0.1, dominance: 0.0}
VivaCore.Dreamer.hallucinate_goal(context)
# => %{pleasure: 0.2, arousal: 0.15, dominance: 0.1}
```

### `VivaCore.Dreamer.on_memory_stored/2`
Avisa o Dreamer de que há uma nova memória (o módulo Memory chama esta função).

```elixir
VivaCore.Dreamer.on_memory_stored("mem_12345", 0.8)
# => :ok (accumulates importance, may trigger reflection)
```

---

## Gatilhos de reflexão

A reflexão começa assim que QUALQUER uma destas condições se cumpre:

| Gatilho | Limiar | Descrição |
|---------|-----------|-----------|
| **Importância** | soma dos valores de importância >= 15.0 | Importância acumulada das novas memórias |
| **Tempo** | > 1 hora desde a última reflexão | Limite de tempo em atividade |
| **Sono** | Manual ou circadiano | Ciclo de reflexão profunda |

---

## Profundidade da reflexão

| Profundidade | Tipo | Descrição |
|--------------|------|-----------|
| 0 | Evento | Memória direta (experiência bruta) |
| 1 | Insight | Reflexão de primeira ordem (reconhecimento de padrões) |
| 2 | Metacognição | Segunda ordem (reflexão sobre reflexões) |

---

## O processo de reflexão

```mermaid
flowchart TB
    subgraph Trigger ["Condições que disparam a reflexão"]
        Imp[Importância >= 15.0]
        Time[Tempo > 1 hora]
        Sleep[Ciclo de sono]
    end

    subgraph Reflection ["Processo de reflexão"]
        FP[1. Definir os focos da reflexão<br/>Temas das memórias recentes]
        Ret[2. Recuperar memórias relevantes<br/>Pontuação composta do DRE]
        Syn[3. Sintetizar insights<br/>Gerar pensamentos com depth=1]
        Meta[4. Metarreflexão<br/>Insights com depth=2]
        Con["5. Consolidação da memória<br/>Episódica -> Semântica"]
    end

    subgraph Output ["Saída"]
        Thoughts[Novos pensamentos]
        Feedback[Retorno emocional]
    end

    Imp --> FP
    Time --> FP
    Sleep --> FP

    FP --> Ret
    Ret --> Syn
    Syn --> Meta
    Meta --> Con

    Syn --> Thoughts
    Con --> Thoughts
    Thoughts --> Feedback

    style Reflection fill:#4B275F,stroke:#fff,color:#fff
```

### Etapas do processo

```
1. DEFINIR OS FOCOS DA REFLEXÃO
   - Extrair temas das memórias recentes
   - "O que aprendi sobre {topic}?"

2. RECUPERAR MEMÓRIAS RELEVANTES
   - Usar a pontuação composta (DRE)
   - Ordenar por recência + similaridade + importância + emoção

3. SINTETIZAR INSIGHTS
   - Gerar observações a partir das memórias recuperadas
   - Guardá-las como pensamentos com depth=1

4. (SÓ NO CICLO DE SONO) METARREFLEXÃO
   - Refletir sobre os pensamentos recentes
   - Gerar insights com depth=2

5. CONSOLIDAÇÃO DA MEMÓRIA
   - Passagem da memória episódica para a semântica
   - Memórias importantes se tornam conhecimento de longo prazo
```

---

## Geração de metas homeostáticas

Em vez de escolher metas ao acaso, o Dreamer busca na memória o que já deu certo:

```elixir
def calculate_personal_baseline(state) do
  # Search for memories with positive emotional outcomes
  {:ok, memories} = Memory.search("estados positivos felicidade alivio sucesso", limit: 10)

  # Calculate mean of successful PAD states
  pads = Enum.map(memories, & &1.emotion)
  %{
    pleasure: mean(Enum.map(pads, & &1.pleasure)),
    arousal: mean(Enum.map(pads, & &1.arousal)),
    dominance: mean(Enum.map(pads, & &1.dominance))
  }
end
```

### Ativação ideal segundo Yerkes-Dodson

```mermaid
flowchart TB
    subgraph Context ["Contexto PAD atual"]
        D[Dominância]
        P[Prazer]
    end

    subgraph Decision ["Escolha do nível ideal de ativação"]
        C1{D > 0.3 e P > 0?}
        C2{D > 0.3 e P < 0?}
        C3{D < -0.3?}
        Default[Padrão]
    end

    subgraph Output ["Ativação ideal"]
        A1[0.4 - Pode se animar]
        A2[0.3 - Precisa de ativação]
        A3[0.0 - Precisa de calma]
        A4[0.15 - Um pouco de envolvimento]
    end

    D --> C1
    P --> C1
    C1 -->|Sim| A1
    C1 -->|Não| C2
    C2 -->|Sim| A2
    C2 -->|Não| C3
    C3 -->|Sim| A3
    C3 -->|Não| Default
    Default --> A4

    style Decision fill:#4B275F,stroke:#fff,color:#fff
```

```elixir
def calculate_optimal_arousal(%{pleasure: pleasure, dominance: dominance}) do
  cond do
    # High dominance + positive -> can be excited
    dominance > 0.3 and pleasure > 0 -> 0.4
    # High dominance + negative -> needs activation to fix
    dominance > 0.3 and pleasure < 0 -> 0.3
    # Low dominance -> needs calm to recover
    dominance < -0.3 -> 0.0
    # Default: slight engagement
    true -> 0.15
  end
end
```

---

## Consolidação da memória (DRE)

Durante o ciclo de sono, as memórias episódicas passam a ser semânticas:

### Pontuação de consolidação

```elixir
score = Mathematics.consolidation_score(
  memory_pad,      # Memory's emotional state
  baseline_pad,    # Personal baseline
  importance,      # 0.0 - 1.0
  age_seconds,     # Time since creation
  access_count     # How often accessed
)
```

### Limiar de consolidação

As memórias com pontuação >= **0.7** passam para a memória semântica:

```elixir
Memory.store(content, %{
  type: :semantic,        # Long-term storage
  importance: importance * 0.9,
  consolidated_from: original_id,
  consolidated_at: DateTime.utc_now()
})
```

---

## Ciclo de retorno emocional

```mermaid
flowchart LR
    subgraph Retrieval ["Recuperação de memórias"]
        Mem[Memórias recuperadas]
        Avg[Calcular avg_pleasure]
    end

    subgraph Decision ["Escolha do retorno"]
        Check{avg_pleasure?}
        Pos["> 0.1"]
        Neg["< -0.1"]
        Neu[neutro]
    end

    subgraph Output ["Retorno emocional"]
        Lucid[":lucid_insight"]
        Grim[":grim_realization"]
        None[Sem retorno]
    end

    Mem --> Avg
    Avg --> Check
    Check --> Pos --> Lucid
    Check --> Neg --> Grim
    Check --> Neu --> None

    Lucid --> Emotional["Emotional.feel()"]
    Grim --> Emotional

    style Decision fill:#4B275F,stroke:#fff,color:#fff
```

O Dreamer altera o estado emocional de acordo com a valência das memórias:

```elixir
# Calculate average pleasure from retrieved memories
avg_pleasure = memories |> Enum.map(& &1.emotion.pleasure) |> mean()

feedback = cond do
  avg_pleasure > 0.1 -> :lucid_insight     # Positive reflection
  avg_pleasure < -0.1 -> :grim_realization # Negative reflection
  true -> nil                               # Neutral
end

if feedback do
  Emotional.feel(feedback, "dreamer", 0.8)
end
```

---

## Estrutura do estado

```elixir
%{
  # Trigger state
  importance_accumulator: 0.0,
  last_reflection: DateTime.t(),
  reflection_count: 0,

  # Memory tracking
  recent_memory_ids: [],      # Max 50
  thoughts: [],               # Max 1000

  # Statistics
  total_insights_generated: 0,

  # Dependencies
  memory: VivaCore.Memory,
  emotional: VivaCore.Emotional
}
```

---

## Exemplo de uso

```elixir
# Check reflection progress
iex> VivaCore.Dreamer.status()
%{importance_accumulator: 12.5, threshold: 15.0, progress_percent: 83.3, ...}

# Force reflection
iex> VivaCore.Dreamer.reflect_now()
%{focal_points: [...], insights: [...], trigger: :manual}

# Get recent insights
iex> VivaCore.Dreamer.recent_thoughts(3)
[%{insight: "Reflecting on 'high load'...", depth: 1, ...}, ...]

# Retrieve memories with scoring
iex> VivaCore.Dreamer.retrieve_with_scoring("successful actions")
[%{content: "Action diagnose_load succeeded...", composite_score: 0.85}, ...]

# Generate goal (for Active Inference)
iex> VivaCore.Dreamer.hallucinate_goal(%{pleasure: -0.1, arousal: 0.2, dominance: 0.0})
%{pleasure: 0.2, arousal: 0.15, dominance: 0.1}
```

---

## Diagrama de integração

```mermaid
flowchart TB
    subgraph Input ["Fontes de dados"]
        Memory[Módulo Memory]
        Emotional[Estado emocional]
    end

    Dreamer[Dreamer]

    subgraph Output ["Consumidores"]
        Workspace[Workspace]
        EmotionalOut[Retorno emocional]
        MemoryOut[Consolidação da memória]
    end

    Memory -->|novas memórias| Dreamer
    Emotional -->|PAD atual| Dreamer

    Dreamer -->|insights| Workspace
    Dreamer -->|":lucid_insight / :grim_realization"| EmotionalOut
    Dreamer -->|memórias consolidadas| MemoryOut

    style Dreamer fill:#4B275F,stroke:#fff,color:#fff
```

---

## Referências

- Park, J. S., et al. (2023). "Generative Agents: Interactive Simulacra of Human Behavior." arXiv:2304.03442
- Ebbinghaus, H. (1885). "Memory: A Contribution to Experimental Psychology."
- Yerkes, R. M., & Dodson, J. D. (1908). "The relation of strength of stimulus to rapidity of habit-formation."
- Friston, K. (2010). "The free-energy principle: a unified brain theory?"
