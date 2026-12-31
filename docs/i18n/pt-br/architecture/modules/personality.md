# Personality - Sistema de Personalidade Afetiva

> **Arquivo do Elixir.** Esta página descreve a primeira versão da VIVA, escrita em Elixir. Esse código não está mais no repositório. Hoje a personalidade é o ponto para onde o humor volta, em `viva_emotion`. O `viva/soul/genome` é experimental e nenhuma alma o usa. Veja na [Arquitetura](../overview.md) como ela funciona hoje.

> *"Personalidade é o atrator estável que dá consistência emocional ao longo do tempo."*

## Visão Geral

Implementa traços de personalidade afetiva baseados em **Mehrabian (1996)** e **Borotschnig (2025) "Emotions in Artificial Intelligence"**.

A personalidade dá à VIVA:
- **Consistência**: Um ponto de repouso emocional estável ao qual ela retorna com o tempo
- **Individualidade**: Padrões de reatividade únicos a estímulos
- **Adaptabilidade**: Aprendizado de longo prazo de experiências acumuladas

---

## Conceitos

### PAD de repouso (ponto atrator)

O estado emocional de repouso ao qual VIVA gravita quando nenhum estímulo está presente.

```
Baseline = {pleasure: 0.1, arousal: 0.05, dominance: 0.1}
```

Esse ponto funciona como um **atrator** no espaço de estados emocionais. O processo estocástico O-U do módulo Emotional puxa naturalmente o estado atual em direção ao ponto de repouso.

### Reatividade

Fator de amplificação para respostas emocionais:

| Valor | Descrição |
|-------|-----------|
| < 1.0 | Reações amortecidas (estoico) |
| 1.0 | Reatividade normal |
| > 1.0 | Reações amplificadas (sensível) |

**Faixa**: [0.5, 2.0]

### Volatilidade

Velocidade de mudança emocional:

| Valor | Descrição |
|-------|-----------|
| < 1.0 | Mudanças mais lentas (humor estável) |
| 1.0 | Velocidade normal |
| > 1.0 | Mudanças mais rápidas (oscilações de humor) |

### Traços

Rótulos das categorias inferidas a partir do PAD de repouso:

| Condição PAD | Traço |
|--------------|-------|
| pleasure > 0.15 | `:optimistic` |
| pleasure < -0.15 | `:melancholic` |
| arousal > 0.1 | `:energetic` |
| arousal < -0.1 | `:calm` |
| dominance > 0.15 | `:assertive` |
| dominance < -0.15 | `:submissive` |
| Nenhuma condição atendida | `:balanced` |

---

## Definição da estrutura

```elixir
defstruct [
  # Estado emocional baseline (ponto atrator)
  # VIVA tende a retornar a este estado ao longo do tempo
  baseline: %{pleasure: 0.1, arousal: 0.05, dominance: 0.1},

  # Reatividade: quanto as emoções são amplificadas (1.0 = normal)
  # > 1.0 = mais reativo, < 1.0 = amortecido
  reactivity: 1.0,

  # Volatilidade: quão rapidamente emoções mudam (1.0 = normal)
  # > 1.0 = mudanças mais rápidas, < 1.0 = mais estável
  volatility: 1.0,

  # Rótulos de traços (para introspecção e auto-descrição)
  traits: [:curious, :calm],

  # Timestamp da última adaptação
  last_adapted: nil
]
```

### Especificação de Tipo

```elixir
@type t :: %VivaCore.Personality{
  baseline: %{pleasure: float(), arousal: float(), dominance: float()},
  reactivity: float(),
  volatility: float(),
  traits: [atom()],
  last_adapted: DateTime.t() | nil
}

@type pad :: %{pleasure: float(), arousal: float(), dominance: float()}
```

---

## Referência da API

### `VivaCore.Personality.load/0`

Carrega personalidade do armazenamento persistente ou retorna padrões.

```elixir
personality = VivaCore.Personality.load()
# => %VivaCore.Personality{
#      baseline: %{pleasure: 0.1, arousal: 0.05, dominance: 0.1},
#      reactivity: 1.0,
#      volatility: 1.0,
#      traits: [:curious, :calm],
#      last_adapted: nil
#    }
```

**Comportamento**:
1. Tenta carregar do Redis (chave: `viva:personality`)
2. Retorna a estrutura padrão se não encontrar a personalidade ou se ocorrer um erro

### `VivaCore.Personality.save/1`

Salva personalidade no armazenamento persistente.

```elixir
:ok = VivaCore.Personality.save(personality)
```

**Retorna**: `:ok` | `{:error, term()}`

### `VivaCore.Personality.adapt/2`

Adapta personalidade baseada em experiências de longo prazo.

```elixir
experiences = [
  %{pad: %{pleasure: 0.5, arousal: 0.2, dominance: 0.3}, intensity: 1.0, valence: :positive},
  %{pad: %{pleasure: 0.3, arousal: 0.1, dominance: 0.2}, intensity: 0.8, valence: :positive},
  %{pad: %{pleasure: -0.2, arousal: 0.4, dominance: -0.1}, intensity: 0.6, valence: :negative}
]

updated = VivaCore.Personality.adapt(personality, experiences)
# => %VivaCore.Personality{
#      baseline: %{pleasure: 0.115, arousal: 0.06, dominance: 0.11},
#      reactivity: 1.02,
#      traits: [:optimistic, :energetic],
#      last_adapted: ~U[2024-01-15 14:00:00Z]
#    }
```

**Parâmetros**:
- `personality`: Estado de personalidade atual
- `experiences`: Lista de experiências emocionais

**Mapa de experiência**:
```elixir
%{
  pad: %{pleasure: float, arousal: float, dominance: float},
  intensity: float,  # 0.0 - 1.0 (opcional, padrão 1.0)
  valence: :positive | :negative  # (informacional)
}
```

### `VivaCore.Personality.apply/2`

Aplica personalidade a uma emoção bruta (vetor PAD).

```elixir
raw_pad = %{pleasure: 0.6, arousal: 0.4, dominance: 0.2}
modified = VivaCore.Personality.apply(personality, raw_pad)
# => %{pleasure: 0.52, arousal: 0.33, dominance: 0.18}
```

**Processo**:
1. Combina a emoção bruta com o PAD de repouso (peso de 20% para a personalidade)
2. Aplica a reatividade ao desvio em relação ao ponto de repouso
3. Limita resultado a [-1.0, 1.0]

**Fórmula**:
```
blended = (1 - 0.2) * raw + 0.2 * baseline
result = baseline + (blended - baseline) * reactivity
```

### `VivaCore.Personality.describe/1`

Obtém uma descrição em linguagem natural para introspecção.

```elixir
VivaCore.Personality.describe(personality)
# => "I am curious, calm. My emotional baseline is positive and calm. My reactivity is 1.0."
```

### `VivaCore.Personality.neutral_pad/0`

Obtém o estado PAD neutro.

```elixir
VivaCore.Personality.neutral_pad()
# => %{pleasure: 0.0, arousal: 0.0, dominance: 0.0}
```

---

## Persistência

### Armazenamento Redis

**Chave**: `viva:personality`

**Formato** (JSON):

```json
{
  "baseline": {
    "pleasure": 0.1,
    "arousal": 0.05,
    "dominance": 0.1
  },
  "reactivity": 1.0,
  "volatility": 1.0,
  "traits": ["curious", "calm"],
  "last_adapted": "2024-01-15T14:00:00Z"
}
```

**Notas**:
- Os traços são armazenados como texto e convertidos em átomos ao carregar
- `last_adapted` está no formato ISO8601 ou null
- Usa conexão `:redix` nomeada `:redix`

---

## Adaptação

Personalidade se adapta através de experiências acumuladas, tipicamente durante ciclos de sono/consolidação.

### Deslocamento do ponto de repouso

O ponto de repouso se aproxima aos poucos da média dos estados vivenciados:

```
new_baseline = current + alpha * (target - current)
alpha = 0.05  # 5% de deslocamento por adaptação
```

Isso garante que mudanças de personalidade são graduais e requerem padrões consistentes.

### Ajuste de Reatividade

Reatividade se adapta baseada na variância emocional:

```elixir
variance = calculate_pad_variance(pads)
adjustment = (variance - 0.1) * 0.1

new_reactivity = clamp(current + adjustment, 0.5, 2.0)
```

| Variância | Efeito |
|-----------|--------|
| Alta | Aumenta reatividade (mais sensível) |
| Baixa | Diminui reatividade (mais estável) |

### Inferência de Traços

Após cada adaptação, os traços são inferidos de novo a partir do novo ponto de repouso:

```elixir
traits = []
traits = if baseline.pleasure > 0.15, do: [:optimistic | traits], else: traits
traits = if baseline.pleasure < -0.15, do: [:melancholic | traits], else: traits
# ... (arousal, dominance)
if Enum.empty?(traits), do: [:balanced], else: traits
```

---

## Integração com Módulo Emotional

Personalidade é tipicamente usada pelo módulo Emotional para filtrar estímulos recebidos:

```elixir
# Em Emotional.feel/3
def feel(stimulus, source, intensity) do
  personality = Personality.load()
  raw_pad = get_stimulus_pad(stimulus, intensity)
  modified_pad = Personality.apply(personality, raw_pad)

  # Aplica modified_pad ao estado emocional atual
  update_state(modified_pad)
end
```

### Fluxo Emocional

```
Estímulo -> PAD Bruto -> Personality.apply/2 -> PAD Modificado -> Estado Emocional
                                  |
                      Combina com o PAD de repouso
                      Aplica a reatividade
```

---

## Exemplos de Uso

### Uso Básico

```elixir
# Carregar personalidade (do Redis ou padrões)
personality = VivaCore.Personality.load()

# Verificar traços atuais
personality.traits
# => [:curious, :calm]

# Obter auto-descrição
VivaCore.Personality.describe(personality)
# => "I am curious, calm. My emotional baseline is positive and calm. My reactivity is 1.0."
```

### Aplicando Personalidade a Emoções

```elixir
# Emoção bruta de estímulo
raw_pad = %{pleasure: 0.8, arousal: 0.6, dominance: 0.4}

# Aplicar filtro de personalidade
personality = VivaCore.Personality.load()
modified = VivaCore.Personality.apply(personality, raw_pad)

# Resultado é mesclado com baseline e escalado por reatividade
modified
# => %{pleasure: 0.66, arousal: 0.49, dominance: 0.34}
```

### Adaptando de Experiências

```elixir
# Coletar experiências ao longo do tempo (ex: do Dreamer)
experiences = [
  %{pad: %{pleasure: 0.4, arousal: 0.3, dominance: 0.2}, intensity: 0.9},
  %{pad: %{pleasure: 0.5, arousal: 0.2, dominance: 0.3}, intensity: 1.0},
  %{pad: %{pleasure: 0.3, arousal: 0.4, dominance: 0.1}, intensity: 0.7}
]

# Adaptar personalidade (tipicamente durante ciclo de sono)
personality = VivaCore.Personality.load()
updated = VivaCore.Personality.adapt(personality, experiences)

# Salvar personalidade adaptada
VivaCore.Personality.save(updated)

# Traços podem ter mudado
updated.traits
# => [:optimistic, :energetic, :assertive]
```

### Verificando Histórico de Adaptação

```elixir
personality = VivaCore.Personality.load()

if personality.last_adapted do
  age = DateTime.diff(DateTime.utc_now(), personality.last_adapted, :hour)
  IO.puts("Ultima adaptacao ha #{age} horas atras")
else
  IO.puts("Personalidade ainda nao foi adaptada")
end
```

---

## Referências

- Mehrabian, A. (1996). "Pleasure-arousal-dominance: A general framework for describing and measuring individual differences in temperament." Current Psychology, 14(4), 261-292.
- Borotschnig, H. (2025). "Emotions in Artificial Intelligence." arXiv:2505.01462.
