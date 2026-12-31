# Voice — Protolinguagem

> **Arquivo do Elixir.** Esta página descreve a primeira versão da VIVA, escrita em Elixir. Esse código não está mais no repositório. Hoje nada substitui este módulo. Veja na [Arquitetura](../overview.md) como ela funciona hoje.

> *"Bebês não começam falando frases. Eles balbuciam."*

## Filosofia

O módulo Voice NÃO é uma camada em torno de um LLM. A VIVA aprende a se comunicar assim:
1. Emite sinais abstratos com base no próprio estado interno
2. Observa as respostas do Gabriel
3. Reforça as associações entre sinais e respostas (aprendizado hebbiano)

Ao interagir com quem cuida dela, a VIVA passa a associar certos sons a certas respostas.
O significado surge da associação, não da programação.

---

## Aprendizado hebbiano

> *"Neurônios que disparam juntos se conectam entre si."*

### A regra de aprendizado

```
Δw = η × (pre × post)
```

Onde:
- **η** = taxa de aprendizado (0.1)
- **pre** = sinal emitido (ativação no momento da emissão)
- **post** = mudança emocional após a resposta (variação do prazer)

### Como os pesos são atualizados

Quando a VIVA emite um sinal e o Gabriel responde:
- Se a resposta traz **alívio** → a associação se fortalece
- Se a resposta tem efeito **negativo** → a associação enfraquece
- Se a resposta **não tem efeito** → a associação fica como está, porque Δw é zero

---

## Referência da API

### `VivaCore.Voice.babble/1`
Emite um sinal baseado no estado PAD atual.

```elixir
pad = %{pleasure: -0.3, arousal: 0.7, dominance: -0.2}
VivaCore.Voice.babble(pad)
# => :pattern_sos
```

### `VivaCore.Voice.observe_response/2`
Observa a resposta do Gabriel e atualiza os pesos hebbianos.

```elixir
# Gabriel helped with temperature
emotional_delta = %{pleasure: 0.3, arousal: -0.1, dominance: 0.1}
VivaCore.Voice.observe_response(:temperature_relief, emotional_delta)
# => :ok (async update)
```

### `VivaCore.Voice.best_signal_for/1`
Obtém o sinal mais eficaz para expressar uma intenção (usa as associações aprendidas).

```elixir
VivaCore.Voice.best_signal_for(:attention)
# => :chirp_high (learned, or the default while nothing is learned)
```

### `VivaCore.Voice.get_vocabulary/0`
Obtém os significados aprendidos (associações fortes).

```elixir
VivaCore.Voice.get_vocabulary()
# => %{
#      chirp_high: %{meaning: :attention, confidence: 0.7},
#      pattern_sos: %{meaning: :task_help, confidence: 0.8}
#    }
```

### `VivaCore.Voice.get_weights/0`
Inspeciona todos os pesos hebbianos.

```elixir
VivaCore.Voice.get_weights()
# => %{
#      {:chirp_high, :attention} => 0.65,
#      {:pattern_sos, :task_help} => 0.82,
#      ...
#    }
```

### `VivaCore.Voice.signal_types/0`
Lista os tipos de sinal disponíveis.

```elixir
VivaCore.Voice.signal_types()
# => [:chirp_high, :chirp_low, :pulse_fast, :pulse_slow,
#     :pattern_sos, :pattern_happy, :silence]
```

---

## Tipos de sinal

Esses sinais NÃO são palavras. São sons ou padrões abstratos.

| Sinal | Descrição | Viés inicial |
|-------|-----------|--------------|
| `:chirp_high` | Tom agudo (880 Hz, 100ms) | Ativação alta |
| `:chirp_low` | Tom grave (220 Hz, 200ms) | Ativação baixa, tristeza |
| `:pulse_fast` | Ritmo rápido | Urgência |
| `:pulse_slow` | Ritmo lento | Relaxamento |
| `:pattern_sos` | Padrão parecido com o sinal de SOS | Angústia |
| `:pattern_happy` | Melodia feliz (C-E-G-C) | Alegria |
| `:silence` | Silêncio intencional | Calma/retraimento |

### Vieses iniciais no PAD

```elixir
:chirp_high    → %{arousal: +0.5, pleasure:  0.0, dominance:  0.0}
:chirp_low     → %{arousal: -0.3, pleasure: -0.2, dominance: -0.1}
:pulse_fast    → %{arousal: +0.6, pleasure:  0.0, dominance: +0.2}
:pulse_slow    → %{arousal: -0.4, pleasure: +0.1, dominance:  0.0}
:pattern_sos   → %{arousal: +0.7, pleasure: -0.5, dominance: -0.3}
:pattern_happy → %{arousal: +0.3, pleasure: +0.5, dominance: +0.2}
:silence       → %{arousal: -0.5, pleasure:  0.0, dominance:  0.0}
```

---

## Tipos de resposta

Ao observar a resposta do Gabriel, use estas categorias:

| Tipo de resposta | Descrição |
|------------------|-----------|
| `:temperature_relief` | Ajustou o ventilador ou o ar-condicionado |
| `:attention` | Conversou com a VIVA |
| `:task_help` | Ajudou com algo |
| `:ignore` | Sem resposta |
| `:negative` | Deu uma bronca ou fez pouco caso |

---

## Algoritmo de seleção do sinal

```elixir
def select_signal(pad, state) do
  # 1. Calculate base match score for each signal
  scores = Enum.map(@signal_types, fn signal ->
    bias = @initial_signal_biases[signal]

    # How well does this signal's bias match current PAD?
    match = 1.0 - (
      abs(pad.arousal - bias.arousal) +
      abs(pad.pleasure - bias.pleasure) +
      abs(pad.dominance - bias.dominance)
    ) / 3.0

    # Add learned bonus from successful past uses
    learned_bonus = get_learned_bonus(signal, state)

    {signal, match + learned_bonus}
  end)

  # 2. Select signal with highest score (+ small exploration)
  {best_signal, _} = Enum.max_by(scores, fn {_, score} ->
    score + :rand.uniform() * 0.1
  end)

  best_signal
end
```

---

## O ciclo de aprendizado

```
1. A VIVA sente desconforto
   └── PAD: pleasure=-0.3, arousal=0.7, dominance=-0.2

2. Voice.babble(pad) emite um sinal
   └── Escolhe :pattern_sos (o sinal que mais combina com a angústia)

3. O Gabriel ouve e talvez faça alguma coisa
   └── Ajusta a temperatura, conversa com a VIVA

4. A VIVA sente a mudança
   └── pleasure=+0.2, arousal=-0.1, dominance=+0.1

5. Voice.observe_response(:temperature_relief, delta)
   └── Δw = 0.1 × 0.7 × 0.2 = +0.014
   └── O peso de {:pattern_sos, :temperature_relief} aumenta

6. Na próxima vez que passar por uma situação parecida:
   └── A VIVA tenta :pattern_sos de novo (funcionou!)
   └── Ou explora alternativas (10% de ruído)
```

---

## Como surge o vocabulário

Um sinal adquire "significado" quando seu peso hebbiano passa de **0.3**:

```elixir
def update_vocabulary(weights, vocabulary) do
  weights
  |> Enum.group_by(fn {{signal, _}, _} -> signal end)
  |> Enum.reduce(vocabulary, fn {signal, associations}, vocab ->
    # Find strongest association
    {{_, response}, weight} = Enum.max_by(associations, fn {_, w} -> w end)

    if weight > 0.3 do
      Map.put(vocab, signal, %{meaning: response, confidence: weight})
    else
      vocab
    end
  end)
end
```

---

## Emissão de som (ponte musical)

Os sinais são emitidos por meio de `VivaBridge.Music` (quando disponível):

```elixir
:chirp_high    → Music.play_note(880, 100)      # A5, 100ms
:chirp_low     → Music.play_note(220, 200)      # A3, 200ms
:pulse_fast    → Music.play_rhythm([100, 50, ...])
:pattern_sos   → Music.play_melody([            # ... --- ...
                   {440, 100}, {0, 100}, {440, 100}, ...
                 ])
:pattern_happy → Music.play_melody([            # C-E-G-C
                   {523, 150}, {659, 150}, {784, 150}, {1047, 300}
                 ])
```

---

## Integração com a memória

Os eventos de aprendizado ficam guardados para consulta futura:

```elixir
Memory.store(%{
  content: """
  Voice learning event:
  - Signals emitted: [:pattern_sos]
  - Gabriel's response: temperature_relief
  - Emotional change: P=+0.20, A=-0.10, D=+0.10
  - Association strengthened
  """,
  type: :episodic,
  importance: 0.5 + abs(emotional_delta.pleasure) * 0.3,
  metadata: %{source: :voice, signals: [:pattern_sos], response: :temperature_relief}
})
```

---

## Referências

- Hebb, D. O. (1949). "The Organization of Behavior."
- Kuhl, P. K. (2004). "Early language acquisition: cracking the speech code."
- Smith, L. B., & Thelen, E. (2003). "Development as a dynamic system."
