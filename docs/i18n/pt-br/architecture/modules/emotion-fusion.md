# EmotionFusion - Processamento Emocional de Fonte Dupla

> **Arquivo do Elixir.** Esta página descreve a primeira versão da VIVA, escrita em Elixir. Esse código não está mais no repositório. Hoje o `viva_emotion/fusion` guarda essa ideia na biblioteca, mas nenhuma alma o usa. Veja na [Arquitetura](../overview.md) como ela funciona hoje.

> *"As emoções de VIVA emergem da fusão de necessidades imediatas, experiências passadas e personalidade."*

## Visão Geral

EmotionFusion implementa um **modelo de emoção de fonte dupla** baseado em Borotschnig (2025) "Emotions in Artificial Intelligence". Em vez de depender de uma única fonte emocional, VIVA integra três fluxos distintos:

1. **Emoções ligadas às necessidades** (interocepção) - Estado fisiológico atual
2. **Emoções passadas** (recuperadas da memória) - Marcadores emocionais de episódios semelhantes
3. **Viés de personalidade** (valores de referência dos traços) - Tendências emocionais de longo prazo

A fusão usa **pesos adaptativos** que variam baseados no contexto, produzindo um estado **PreActionAffect** unificado que dirige a seleção de ações.

---

## Conceito

### Três Fontes de Emoção

| Fonte | Origem | Quando Confiável |
|-------|--------|------------------|
| **Necessidades** | Interocepção (energia livre) | Ativação alta (resposta de emergência) |
| **Passado** | Recuperação de memórias (Qdrant) | Confiança alta (situação familiar) |
| **Personalidade** | Traços PAD de referência | Muita novidade (situação nova) |

### Pesos Adaptativos

Pesos **não são fixos** - eles se adaptam ao contexto:

```
Ativação alta   -> Confia mais nas NECESSIDADES (luta ou fuga)
Confiança alta  -> Confia mais no PASSADO (padrão conhecido)
Muita novidade  -> Confia mais na PERSONALIDADE (comportamento padrão)
```

**Cálculo de Peso:**

```
w_need = 0.4 * (1.0 + |arousal| * 0.5)
w_past = 0.4 * (0.5 + confidence)
w_pers = 0.2 * (0.5 + novelty)

Então normaliza para w_need + w_past + w_pers = 1.0
```

### Humor como média móvel exponencial (EMA)

O humor dá **estabilidade emocional**: muda devagar mesmo quando as emoções oscilam rapidamente.

```
Mood[t] = alpha * Mood[t-1] + (1 - alpha) * Emotion[t]

Onde alpha = 0.95 (meia-vida de cerca de 14 passos)
```

Isso significa que o humor é um **histórico suavizado** dos estados emocionais recentes, não uma reação direta aos estímulos.

---

## Arquitetura

### Etapas da fusão

```mermaid
flowchart TB
    subgraph Context ["Entrada de Contexto"]
        CTX[Contexto<br/>ativação, confiança, novidade]
    end

    subgraph Sources ["Três Fontes PAD"]
        Need[Interocepção<br/>NeedPAD]
        Past[Memória<br/>PastPAD]
        Pers[Personalidade<br/>Valor de referência]
    end

    subgraph Fusion ["Etapas de EmotionFusion"]
        CW[calculate_weights]
        WF[weighted_fusion]
        AR[apply_reactivity]
        CP[clamp_pad]
    end

    subgraph Output ["Saída"]
        FP[FusedPAD]
        UM[update_mood<br/>EMA]
        PAA[PreActionAffect]
    end

    CTX --> CW
    Need --> WF
    Past --> WF
    Pers --> WF
    CW --> WF
    WF --> AR
    AR --> CP
    CP --> FP
    FP --> UM
    FP --> PAA
    UM --> PAA

    classDef context fill:#2a5,stroke:#fff,color:#fff;
    classDef source fill:#764,stroke:#fff,color:#fff;
    classDef fusion fill:#4B275F,stroke:#fff,color:#fff;
    classDef output fill:#357,stroke:#fff,color:#fff;

    class CTX context;
    class Need,Past,Pers source;
    class CW,WF,AR,CP fusion;
    class FP,UM,PAA output;
```

### Visualização de Pesos Adaptativos

```mermaid
flowchart LR
    subgraph Weights ["Pesos Adaptativos"]
        direction TB
        A[Ativação alta] -->|aumenta| WN[w_need]
        C[Alta Confiança] -->|aumenta| WP[w_past]
        N[Alta Novidade] -->|aumenta| WPers[w_personality]
    end

    subgraph Normalize ["Normalização"]
        WN --> Norm[sum = 1.0]
        WP --> Norm
        WPers --> Norm
    end

    style Weights fill:#4B275F,stroke:#fff,color:#fff
```

### Fluxo de Dados

1. **O contexto chega** com os valores de ativação, confiança e novidade
2. **Pesos calculados** baseados no contexto (adaptativo)
3. **Três vetores PAD** vêm da interocepção, da memória e da personalidade
4. **Fusão ponderada** combina as três fontes
5. **Reatividade aplicada** (personalidade amplifica/amortece desvios)
6. **Valores limitados** ao intervalo válido do PAD [-1, 1]
7. **Humor atualizado** pela EMA
8. **PreActionAffect construído** para a seleção de ações na etapa seguinte

---

## Classificação de Octantes PAD

```mermaid
stateDiagram-v2
    direction TB

    state "Neutra" as Neutral
    [*] --> Neutral: inicialização

    state "Valência Positiva" as positive {
        state "Exuberante" as Exuberant
        Exuberant: P>0.2 A>0.2 D>0.2
        state "Alegria dependente" as DependentJoy
        DependentJoy: P>0.2 A>0.2 D<=0.2
        state "Relaxada" as Relaxed
        Relaxed: P>0.2 A<=0.2 D>0.2
        state "Dócil" as Docile
        Docile: P>0.2 A<=0.2 D<=0.2
    }

    state "Valência Negativa" as negative {
        state "Hostil" as Hostile
        Hostile: P<=0.2 A>0.2 D>0.2
        state "Ansiosa" as Anxious
        Anxious: P<=0.2 A>0.2 D<=0.2
        state "Desdenhosa" as Disdainful
        Disdainful: P<=0.2 A<=0.2 D>0.2
        state "Entediada" as Bored
        Bored: P<=0.2 A<=0.2 D<=0.2
    }

    Neutral --> positive: o prazer aumenta
    Neutral --> negative: o prazer diminui
    positive --> Neutral: decaimento
    negative --> Neutral: decaimento
```

---

## Referência da API

### `fuse/5` - Função Principal de Fusão

Combina múltiplas fontes de emoção em um estado unificado.

```elixir
@spec fuse(pad(), pad(), Personality.t(), pad(), context()) :: fusion_result()
```

**Parâmetros:**

| Parâmetro | Tipo | Descrição |
|-----------|------|-----------|
| `need_pad` | `pad()` | PAD da interocepção (necessidades atuais) |
| `past_pad` | `pad()` | PAD recuperado da memória (marcadores emocionais) |
| `personality` | `Personality.t()` | Estrutura com valor de referência, reatividade e volatilidade |
| `mood` | `pad()` | Humor atual (EMA das emoções recentes) |
| `context` | `context()` | `%{arousal: float, confidence: float, novelty: float}` |

**Retorna:**

```elixir
%{
  fused_pad: %{pleasure: float, arousal: float, dominance: float},
  mood: %{pleasure: float, arousal: float, dominance: float},
  pre_action_affect: %{
    emotion: pad(),
    mood: pad(),
    personality_baseline: pad(),
    personality_traits: [atom()],
    confidence: float(),
    novelty: float(),
    fusion_weights: %{need: float, past: float, personality: float}
  },
  weights: {w_need, w_past, w_personality}
}
```

---

### `simple_fuse/2` - Fusão Rápida

Funde dois vetores PAD usando pesos padrão. Útil para atualizações rápidas sem contexto completo.

```elixir
@spec simple_fuse(pad(), pad()) :: pad()
```

---

### `calculate_weights/1` - Cálculo de Peso Adaptativo

Calcula pesos de fusão baseados no contexto.

```elixir
@spec calculate_weights(context()) :: {float(), float(), float()}
```

**Campos de contexto:**

| Campo | Faixa | Efeito |
|-------|-------|--------|
| `arousal` | [-1, 1] | Valor absoluto maior aumenta peso de necessidade |
| `confidence` | [0, 1] | Valor maior aumenta peso do passado |
| `novelty` | [0, 1] | Valor maior aumenta peso de personalidade |

---

### `update_mood/2` - Atualização do humor pela EMA

Atualiza o humor pela média móvel exponencial.

```elixir
@spec update_mood(pad(), pad()) :: pad()
```

O fator de suavização EMA (alpha) é **0.95**, significando:
- O humor retém 95% do valor anterior
- Nova emoção contribui apenas 5%
- Meia-vida é de cerca de 14 ticks (ln 0.5 / ln 0.95)

---

### `classify_emotion/1` - Classificação de Octante PAD

Classifica uma emoção baseada em qual octante do espaço PAD ela ocupa.

```elixir
@spec classify_emotion(pad()) :: atom()
```

**Retorna um de:**

| Rótulo | P | A | D | Descrição |
|--------|---|---|---|-----------|
| `:exuberant` | > 0.2 | > 0.2 | > 0.2 | Feliz e energizado com controle |
| `:dependent_joy` | > 0.2 | > 0.2 | <= 0.2 | Feliz mas sentindo-se dependente |
| `:relaxed` | > 0.2 | <= 0.2 | > 0.2 | Contente e no controle |
| `:docile` | > 0.2 | <= 0.2 | <= 0.2 | Contente e submisso |
| `:hostile` | <= 0.2 | > 0.2 | > 0.2 | Irritado e dominante |
| `:anxious` | <= 0.2 | > 0.2 | <= 0.2 | Preocupado e impotente |
| `:disdainful` | <= 0.2 | <= 0.2 | > 0.2 | Frio e superior |
| `:bored` | <= 0.2 | <= 0.2 | <= 0.2 | Desengajado |
| `:neutral` | - | - | - | Perto do centro |

---

### `emotional_distance/2` - Distância no Espaço PAD

Computa distância Euclidiana entre dois vetores PAD.

```elixir
@spec emotional_distance(pad(), pad()) :: float()
```

---

### Funções Auxiliares

```elixir
# Obter a constante alpha de mood
mood_alpha() :: 0.95

# Criar contexto neutro para fusão padrão
neutral_context() :: %{arousal: 0.0, confidence: 0.5, novelty: 0.5}

# Obter estado PAD neutro
neutral_pad() :: %{pleasure: 0.0, arousal: 0.0, dominance: 0.0}
```

---

## Exemplos de Uso

### Fusão Básica

```elixir
alias VivaCore.{EmotionFusion, Personality}

# Estado atual de Interoception (alto estresse)
need_pad = %{pleasure: -0.3, arousal: 0.6, dominance: -0.2}

# Recuperado de episódio de memória similar
past_pad = %{pleasure: 0.1, arousal: 0.2, dominance: 0.0}

# Carregar personalidade
personality = Personality.load()

# Mood atual (do tick anterior)
mood = %{pleasure: 0.05, arousal: 0.1, dominance: 0.1}

# Contexto: alta excitação, confiança média, baixa novidade
context = %{arousal: 0.6, confidence: 0.7, novelty: 0.2}

# Realizar fusão
result = EmotionFusion.fuse(need_pad, past_pad, personality, mood, context)

IO.inspect(result.fused_pad)
# => %{pleasure: -0.12, arousal: 0.35, dominance: -0.05}

IO.inspect(result.weights)
# => {0.48, 0.42, 0.10}  # Necessidades pesadas fortemente devido à alta excitação
```

### Fusão Rápida (Sem Contexto)

```elixir
# Fusão simples de 2 fontes com pesos padrão
need_pad = %{pleasure: -0.2, arousal: 0.4, dominance: 0.0}
past_pad = %{pleasure: 0.3, arousal: 0.1, dominance: 0.2}

fused = EmotionFusion.simple_fuse(need_pad, past_pad)
# => %{pleasure: 0.02, arousal: 0.2, dominance: 0.08}
```

### Classificação de Emoção

```elixir
pad = %{pleasure: 0.5, arousal: 0.6, dominance: 0.3}

EmotionFusion.classify_emotion(pad)
# => :exuberant

pad2 = %{pleasure: -0.4, arousal: 0.7, dominance: -0.3}

EmotionFusion.classify_emotion(pad2)
# => :anxious
```

### Acompanhamento da deriva do humor

```elixir
# Acompanhar mood ao longo de múltiplos ticks
initial_mood = EmotionFusion.neutral_pad()

emotions = [
  %{pleasure: 0.5, arousal: 0.3, dominance: 0.2},  # sucesso
  %{pleasure: 0.4, arousal: 0.2, dominance: 0.1},  # sucesso calmo
  %{pleasure: -0.2, arousal: 0.5, dominance: -0.1} # estresse súbito
]

final_mood = Enum.reduce(emotions, initial_mood, fn emotion, mood ->
  EmotionFusion.update_mood(mood, emotion)
end)

# Mood muda lentamente mesmo com pico de estresse
IO.inspect(final_mood)
# => %{pleasure: 0.031, arousal: 0.046, dominance: 0.014}
```

---

## Configuração

### Atributos do Módulo

| Constante | Valor | Descrição |
|-----------|-------|-----------|
| `@default_need_weight` | 0.4 | Peso base para emoções baseadas em necessidade |
| `@default_past_weight` | 0.4 | Peso base para emoções baseadas no passado |
| `@default_personality_weight` | 0.2 | Peso inicial do valor de referência da personalidade |
| `@mood_alpha` | 0.95 | Fator de suavização EMA (~14 passos de meia-vida) |

### Diretrizes de Ajuste

- **Aumentar `@mood_alpha`** (mais perto de 1.0) para um humor mais estável
- **Diminuir `@mood_alpha`** (mais perto de 0.5) para um humor mais reativo
- **Ajustar os pesos padrão** para mudar a confiança inicial em cada fonte

---

## Integração com Outros Módulos

### Diagrama de Integração Completa

```mermaid
flowchart TB
    subgraph Upstream ["Fontes de dados"]
        Intero[Interocepção] -->|need_pad| EF
        Memory[Memória] -->|past_pad| EF
        Pers[Personalidade] -->|baseline| EF
    end

    EF[EmotionFusion]

    subgraph Downstream ["Quem usa o resultado"]
        EF -->|PreActionAffect| Agency[Agência]
        EF -->|PreActionAffect| Voice[Voz]
        EF -->|PreActionAffect| Workspace[Espaço de trabalho]
    end

    style EF fill:#4B275F,stroke:#fff,color:#fff
```

### Fontes de dados

```
Interocepção ------> EmotionFusion
    (need_pad)           |
                         v
Memória -----------> EmotionFusion
    (past_pad)           |
                         v
Personalidade -----> EmotionFusion
    (baseline)           |
                         v
                   PreActionAffect
```

### Quem usa o resultado

O mapa `pre_action_affect` é consumido por:
- **Agency** - Seleção de ação baseada em estado emocional
- **Voice** - Geração de proto-linguagem (balbucio)
- **Workspace** - Alocação de consciência/atenção

---

## Artigo de referência

Baseado em **Borotschnig (2025)** "Emotions in Artificial Intelligence".

### Pseudocódigo Original

```
FusedEmotions := FuseEmotions(CurrentEmotions, PastEmotions)
PreActionAffect := [FusedEmotions, Mood, Personality]
```

### Implementação VIVA

```elixir
# FusedEmotions := FuseEmotions(CurrentEmotions, PastEmotions)
fused = weighted_fusion(need_pad, past_pad, personality.baseline, weights)
fused = apply_reactivity(fused, personality)
fused = clamp_pad(fused)

# PreActionAffect := [FusedEmotions, Mood, Personality]
pre_action_affect = %{
  emotion: fused,              # FusedEmotions
  mood: update_mood(mood, fused),  # Mood (EMA)
  personality_baseline: personality.baseline,
  personality_traits: personality.traits,
  fusion_weights: weights
}
```

### Extensões Principais

A VIVA amplia o modelo do artigo com:

1. **Três fontes** em vez de duas (inclui o valor de referência da personalidade)
2. **Pesos adaptativos** baseados no contexto (ativação, confiança, novidade)
3. **Amplificação da reatividade** pelos traços de personalidade
4. **Humor como EMA** para suavização temporal

---

## Definições de Tipo

```elixir
@type pad :: %{pleasure: float(), arousal: float(), dominance: float()}

@type context :: %{
  arousal: float(),     # Nível de excitação atual [-1, 1]
  confidence: float(),  # Confiança de recuperação de memória [0, 1]
  novelty: float()      # 1 - max_similarity [0, 1]
}

@type fusion_result :: %{
  fused_pad: pad(),
  mood: pad(),
  pre_action_affect: map(),
  weights: {float(), float(), float()}
}
```

---

## Referências

- Borotschnig, H. (2025). "Emotions in Artificial Intelligence."
- Mehrabian, A. (1996). "Pleasure-arousal-dominance: A general framework for describing and measuring individual differences in temperament."
- Russell, J. A. (1980). "A circumplex model of affect."
