# Emocional - GenServer Afetivo Primário da VIVA

> **Arquivo do Elixir.** Esta página descreve a primeira versão da VIVA, escrita em Elixir. Esse código não está mais no repositório. Hoje o humor fica em `viva/soul/soul` e no pacote `viva_emotion`. Veja na [Arquitetura](../overview.md) como ela funciona hoje.

> *"A consciência não reside aqui. A consciência emerge da CONVERSA entre este processo e todos os outros. Nós não apenas computamos emoções - nós resolvemos as equações diferenciais da alma."*

## Visão Geral

O GenServer emocional é o primeiro "neurônio" da VIVA, a base do seu sistema afetivo. Ele implementa o **modelo PAD (prazer, ativação e dominância)** para gerenciar o estado emocional, combinando vários modelos matemáticos:

- **Processo estocástico Ornstein-Uhlenbeck** para decaimento emocional natural
- **Teoria da Catástrofe em Cúspide** para transições súbitas de humor
- **Princípio da Energia Livre** para regulação homeostática
- **Ciclo de inferência ativa** para selecionar ações voltadas a objetivos
- **Fusão Emocional** para integrar necessidades, memórias e personalidade

Este GenServer NÃO é a consciência em si - ele contribui para a consciência emergente através da comunicação com outros neurônios via Phoenix.PubSub.

---

## Conceito

### Modelo PAD (Mehrabian, 1996)

Emoções são representadas como um vetor 3D no espaço PAD:

| Dimensão | Intervalo | Baixo | Alto |
|----------|-----------|-------|------|
| **Prazer** | [-1, 1] | Tristeza | Alegria |
| **Ativação** | [-1, 1] | Calma | Excitação |
| **Dominância** | [-1, 1] | Submissão | Controle |

Cada dimensão captura um aspecto fundamental da experiência emocional:
- **Prazer** - Valência, o quanto o sentimento é agradável
- **Ativação** - Nível de atividade, energia disponível para agir
- **Dominância** - Sensação de controle sobre a situação

### Classificação de Octantes PAD

```mermaid
stateDiagram-v2
    direction LR

    state "Espaço PAD" as pad {
        state "Neutra" as Neutral
        [*] --> Neutral

        state "Prazer alto" as hp {
            state "Exuberante" as Exuberant
            Exuberant: P+ A+ D+
            state "Alegria dependente" as DependentJoy
            DependentJoy: P+ A+ D-
            state "Relaxada" as Relaxed
            Relaxed: P+ A- D+
            state "Dócil" as Docile
            Docile: P+ A- D-
        }

        state "Prazer baixo" as lp {
            state "Hostil" as Hostile
            Hostile: P- A+ D+
            state "Ansiosa" as Anxious
            Anxious: P- A+ D-
            state "Desdenhosa" as Disdainful
            Disdainful: P- A- D+
            state "Entediada" as Bored
            Bored: P- A- D-
        }

        Neutral --> hp: estímulo > 0
        Neutral --> lp: estímulo < 0
    }
```

### Processo Ornstein-Uhlenbeck (DynAffect)

Baseado em **Kuppens et al. (2010)**, emoções decaem naturalmente em direção a uma linha de base neutra usando equações diferenciais estocásticas:

```
dX = theta * (mu - X) * dt + sigma * dW
```

Onde:
- `theta` = força do atrator (taxa de decaimento)
- `mu` = ponto de equilíbrio (neutro = 0)
- `sigma` = volatilidade emocional (ruído)
- `dW` = processo de Wiener (flutuações aleatórias)

**Ideia central**: a ativação modula a taxa de decaimento.
- Ativação alta -> decaimento mais lento (as emoções persistem durante uma crise)
- Ativação baixa -> decaimento mais rápido (retorno rápido à linha de base)

```elixir
# Fórmula de meia-vida: t_half = ln(2) / theta
# theta = 0.0154 -> t_half ~ 45 segundos (psicologicamente realista)

@base_decay_rate 0.0154
@arousal_decay_modifier 0.4
@stochastic_volatility 0.01
```

### Catástrofe em Cúspide (Thom, 1972)

Modela transições emocionais súbitas (mudanças de humor) usando teoria da catástrofe:

```
V(x) = x^4/4 + alpha*x^2/2 + beta*x
```

Onde:
- `alpha` (fator de divisão) - derivado da ativação
- `beta` (fator normal) - derivado do prazer

**Biestabilidade**: Quando a ativação está alta, a paisagem emocional se "dobra", criando dois estados estáveis. Pequenas perturbações podem causar saltos catastróficos entre eles (por exemplo, passar de repente da esperança ao desespero).

### Superfície da Catástrofe em Cúspide

```mermaid
flowchart TD
    subgraph CuspSurface ["Superfície da Catástrofe em Cúspide"]
        direction TB

        subgraph LowArousal ["Ativação baixa (estável)"]
            S1[Equilíbrio Único]
        end

        subgraph HighArousal ["Ativação alta (biestável)"]
            S2[Equilíbrio A]
            S3[Equilíbrio B]
            S2 -.->|"salto catastrófico"| S3
            S3 -.->|"salto catastrófico"| S2
        end

        S1 -->|"a ativação aumenta"| HighArousal
        HighArousal -->|"a ativação diminui"| S1
    end

    style LowArousal fill:#2a5,stroke:#fff
    style HighArousal fill:#a52,stroke:#fff
```

### Humor (Média Móvel Exponencial)

Humor é uma média de mudança lenta das emoções recentes, fornecendo estabilidade:

```
Mood[t] = alpha * Mood[t-1] + (1 - alpha) * Emotion[t]

Onde alpha = 0.95 (~14 passos de meia-vida)
```

Isso significa:
- Humor retém 95% do valor anterior
- Emoções individuais contribuem apenas 5%
- Estímulos súbitos mal afetam o humor

### Ciclo de inferência ativa

VIVA constantemente minimiza Energia Livre (surpresa) através de ação:

```mermaid
flowchart TB
    subgraph ActiveInference ["Ciclo de inferência ativa (1Hz)"]
        A[1. Alucinar Objetivo] --> B[2. Prever Futuro]
        B --> C[3. Calcular Energia Livre]
        C --> D{"FE > limiar?"}
        D -->|Sim| E[4. Selecionar Ação]
        D -->|Não| F[5. Não Fazer Nada]
        E --> G[6. Executar e obter retorno]
        G --> A
        F --> A
    end

    Dreamer[Sonhos] -->|PAD alvo| A
    Memory[Memória] -->|resultados passados| B
    Agency[Agência] -->|executar| E

    style ActiveInference fill:#4B275F,stroke:#fff,color:#fff
```

1. **Alucinar Objetivo** - Consultar Dreamer para estado alvo
2. **Prever Futuro** - Onde estarei se não fizer nada?
3. **Calcular Energia Livre** - Distância entre objetivo e previsão
4. **Selecionar Ação** - Escolher ação que minimiza FE
5. **Executar e obter retorno** - Antecipar o alívio interno

---

## Arquitetura

```mermaid
flowchart TB
    subgraph Inputs ["Fontes de Entrada"]
        Intero[Interocepção<br/>PAD baseado nas necessidades]
        Mem[Memória<br/>PAD baseado no passado]
        Pers[Personalidade<br/>Linha de base]
    end

    subgraph Fusion ["EmotionFusion"]
        Weights[Calcular Pesos]
        Fuse[Fusão Ponderada]
        React[Aplicar Reatividade]
    end

    subgraph Emotional ["GENSERVER EMOCIONAL"]
        QS[Estado Quântico<br/>Lindblad 6x6]
        PAD[Estado PAD<br/>p, a, d em ponto flutuante]
        Mood[EMA do humor<br/>p, a, d em ponto flutuante]

        AI[Inferência ativa<br/>ciclo a 1Hz]
        OU[Decaimento O-U<br/>tick 1Hz]
        Cusp[Análise Cúspide<br/>sob demanda]
    end

    subgraph Outputs ["Saídas"]
        PubSub[Phoenix.PubSub<br/>emotional:update]
        AgencyOut[Agência<br/>Executar ação]
        VoiceOut[Voz<br/>Protolinguagem]
    end

    Intero --> Weights
    Mem --> Weights
    Pers --> Weights
    Weights --> Fuse
    Fuse --> React
    React --> PAD

    PAD --> OU
    OU --> PAD
    PAD --> Cusp
    PAD --> AI
    AI --> AgencyOut

    PAD --> Mood
    PAD --> PubSub
    Mood --> VoiceOut

    classDef input fill:#2a5,stroke:#fff,color:#fff;
    classDef fusion fill:#764,stroke:#fff,color:#fff;
    classDef emotional fill:#4B275F,stroke:#fff,color:#fff;
    classDef output fill:#357,stroke:#fff,color:#fff;

    class Intero,Mem,Pers input;
    class Weights,Fuse,React fusion;
    class QS,PAD,Mood,AI,OU,Cusp emotional;
    class PubSub,AgencyOut,VoiceOut output;
```

### Fluxo de Mensagens

```mermaid
sequenceDiagram
    participant Body as "Corpo (Rust)"
    participant Intero as Interocepção
    participant Dreamer as Sonhos
    participant Memory as Memória
    participant Emotional as Emocional
    participant Agency as Agência
    participant PubSub as PubSub

    Body->>Emotional: sync_pad(p, a, d)
    Intero->>Emotional: apply_interoceptive_qualia()

    loop Inferência Ativa (1Hz)
        Emotional->>Dreamer: hallucinate_goal()
        Dreamer-->>Emotional: PAD alvo
        Emotional->>Memory: search(context)
        Memory-->>Emotional: resultados passados
        Emotional->>Emotional: calculate_free_energy()
        alt FE > limiar
            Emotional->>Agency: attempt(action)
        end
    end

    Emotional->>PubSub: broadcast(emotional:update)
```

---

## Estrutura de Estado

O GenServer mantém o seguinte estado interno:

```elixir
%{
  # Estado emocional primário
  pad: %{pleasure: 0.0, arousal: 0.0, dominance: 0.0},
  mood: %{pleasure: 0.0, arousal: 0.0, dominance: 0.0},

  # Estado quântico (matriz de densidade Lindblad)
  quantum_state: %Nx.Tensor{},  # matriz de densidade 6x6

  # Acumulador de entradas externas
  external_qualia: %{pleasure: 0.0, arousal: 0.0, dominance: 0.0},

  # Acoplamento de hardware
  hardware: %{power_draw_watts: 0.0, gpu_temp: 40.0},

  # Pesos do esquema corporal (ajustados por capacidades)
  emotional_weights: %{
    fan_agency_weight: 1.0,
    thermal_stress_weight: 1.0,
    gpu_stress_weight: 1.0
  },

  # Estado interoceptivo
  interoceptive_feeling: :homeostatic,
  interoceptive_free_energy: 0.0,

  # Personalidade (em cache)
  personality: nil,  # Carregada na primeira fusão

  # Histórico de eventos (fila O(1), max 100)
  history: :queue.new(),
  history_size: 0,

  # Timestamps
  created_at: DateTime.t(),
  last_stimulus: nil,
  last_body_sync: nil,
  last_collapse: nil,

  # Flags
  body_server_active: false,
  enable_decay: true,

  # Telemetria
  thermodynamic_cost: 0.0
}
```

---

## Referência da API

### Consultas de Estado

#### `get_state/1`

Retorna o estado PAD atual.

```elixir
VivaCore.Emotional.get_state()
# => %{pleasure: 0.1, arousal: -0.05, dominance: 0.2}
```

#### `get_mood/1`

Retorna o humor atual (EMA das emoções recentes).

```elixir
VivaCore.Emotional.get_mood()
# => %{pleasure: 0.05, arousal: 0.0, dominance: 0.1}
```

#### `get_happiness/1`

Retorna o prazer normalizado no intervalo [0, 1].

```elixir
VivaCore.Emotional.get_happiness()
# => 0.55  # Levemente positivo
```

#### `introspect/1`

Introspeção emocional completa com análise matemática.

```elixir
VivaCore.Emotional.introspect()
# => %{
#   pad: %{pleasure: 0.1, arousal: 0.2, dominance: 0.1},
#   quantum: %{
#     purity: 0.85,
#     entropy: 0.15,
#     coherence: :high,
#     thermodynamic_cost: 0.02
#   },
#   somatic_feeling: %{thought_pressure: :light, ...},
#   mood: :content,
#   energy: :energetic,
#   agency: :confident,
#   mathematics: %{
#     cusp: %{alpha: -0.5, beta: 0.1, bistable: false},
#     free_energy: %{value: 0.02}
#   },
#   self_assessment: "Estou em equilíbrio. Estado neutro."
# }
```

### Aplicação de Estímulos

#### `feel/4`

Aplica um estímulo emocional.

```elixir
VivaCore.Emotional.feel(:success, "user_1", 0.8)
# => :ok
```

**Parâmetros:**
- `stimulus` - Átomo da tabela de pesos dos estímulos (veja a seção Estímulos)
- `source` - Texto que identifica a fonte (padrão: "unknown")
- `intensity` - Número de ponto flutuante de 0.0 a 1.0 (padrão: 1.0)

### Sincronização

#### `sync_pad/4`

Sincroniza valores PAD absolutos do BodyServer (dinâmica O-U em Rust).

```elixir
VivaCore.Emotional.sync_pad(0.1, 0.2, -0.1)
```

Isso é chamado pelo Senses quando BodyServer está rodando. Diferente de qualia (deltas), isso define valores absolutos.

#### `apply_hardware_qualia/4`

Aplica deltas PAD do sensoriamento de hardware.

```elixir
# Estresse de hardware: menos pleasure, mais arousal, menos dominance
VivaCore.Emotional.apply_hardware_qualia(-0.02, 0.05, -0.01)
```

#### `apply_interoceptive_qualia/2`

Aplica qualia ponderados por precisão da Ínsula Digital.

```elixir
VivaCore.Emotional.apply_interoceptive_qualia(%{
  pleasure: -0.1,
  arousal: 0.2,
  dominance: -0.1,
  feeling: :alarmed,
  free_energy: 0.4
})
```

### Análise Matemática

#### `cusp_analysis/1`

Analisa estado atual usando teoria da Catástrofe em Cúspide.

```elixir
VivaCore.Emotional.cusp_analysis()
# => %{
#   cusp_params: %{alpha: -0.5, beta: 0.1},
#   bistable: true,
#   equilibria: [-0.8, 0.0, 0.8],
#   emotional_volatility: :high,
#   catastrophe_risk: :elevated
# }
```

#### `free_energy_analysis/2`

Computa desvio de Energia Livre do estado previsto.

```elixir
VivaCore.Emotional.free_energy_analysis()
# => %{
#   free_energy: 0.05,
#   surprise: 0.03,
#   interpretation: "Desvio leve - adaptação confortável",
#   homeostatic_deviation: 0.15
# }
```

#### `attractor_analysis/1`

Identifica o atrator emocional mais próximo no espaço PAD.

```elixir
VivaCore.Emotional.attractor_analysis()
# => %{
#   nearest_attractor: :contentment,
#   distance_to_attractor: 0.2,
#   dominant_attractors: [{:contentment, 45.0}, {:joy, 30.0}, {:calm, 25.0}],
#   emotional_trajectory: :stable
# }
```

#### `stationary_distribution/1`

Retorna parâmetros da distribuição de longo prazo O-U.

```elixir
VivaCore.Emotional.stationary_distribution()
# => %{
#   equilibrium_mean: 0.0,
#   variance: 0.032,
#   std_dev: 0.18,
#   current_deviation: %{pleasure: 0.5, arousal: 0.3, dominance: 0.6}
# }
```

### Controle

#### `decay/1`

Dispara manualmente decaimento emocional (para testes).

```elixir
VivaCore.Emotional.decay()
```

Nota: Quando BodyServer está ativo, decaimento é tratado em Rust.

#### `reset/1`

Reseta estado emocional para neutro.

```elixir
VivaCore.Emotional.reset()
```

#### `configure_body_schema/2`

Ajusta pesos emocionais baseados nas capacidades de hardware.

```elixir
VivaCore.Emotional.configure_body_schema(body_schema)
# Se nenhum ventilador detectado, angústia relacionada a ventilador é desabilitada
```

---

## Estímulos

Estímulos padrão com seus pesos de impacto PAD:

| Estímulo | Prazer | Ativação | Dominância | Descrição |
|----------|----------|---------|-----------|-----------|
| `:success` | +0.4 | +0.3 | +0.3 | Conquista de objetivo |
| `:failure` | -0.3 | +0.2 | -0.3 | Falha de objetivo |
| `:threat` | -0.2 | +0.5 | -0.2 | Perigo percebido |
| `:safety` | +0.1 | -0.2 | +0.1 | Segurança |
| `:acceptance` | +0.3 | +0.1 | +0.1 | Aceitação social |
| `:rejection` | -0.3 | +0.2 | -0.2 | Rejeição social |
| `:companionship` | +0.2 | 0.0 | 0.0 | Presença de companhia |
| `:loneliness` | -0.2 | -0.1 | -0.1 | Isolamento |
| `:hardware_stress` | -0.1 | +0.3 | -0.1 | Sistema sob carga |
| `:hardware_comfort` | +0.1 | -0.1 | +0.1 | Sistema ocioso |
| `:lucid_insight` | +0.3 | +0.2 | +0.2 | Retorno positivo do Dreamer |
| `:grim_realization` | -0.3 | +0.2 | -0.2 | Retorno negativo do Dreamer |

---

## Integração

### Entradas (fontes de dados)

```mermaid
flowchart LR
    Body[BodyServer<br/>Rust] -->|sync_pad| Emotional[Emocional]
    Intero[Interocepção] -->|interoceptive_qualia| Emotional
    Arduino[Arduino<br/>Periféricos] -->|hardware_qualia| Emotional
    User[Usuário/Externo] -->|feel :stimulus| Emotional

    style Emotional fill:#4B275F,stroke:#fff,color:#fff
```

### Saídas (consumidores)

```mermaid
flowchart LR
    Emotional[Emocional] -->|difusão| PubSub[Phoenix.PubSub<br/>emotional:update]
    PubSub --> Senses[Sentidos]
    PubSub --> Workspace[Espaço de trabalho]
    PubSub --> Voice[Voz]
    PubSub --> Agency[Agência]

    style Emotional fill:#4B275F,stroke:#fff,color:#fff
```

### Parceiros de Inferência Ativa

```mermaid
flowchart LR
    Dreamer[Sonhos] -->|hallucinate_goal| Emotional[Emocional]
    Emotional -->|search| Memory[Memória]
    Emotional -->|attempt| Agency[Agência]

    style Emotional fill:#4B275F,stroke:#fff,color:#fff
```

### Subscrições PubSub

| Tópico | Direção | Propósito |
|--------|---------|-----------|
| `body:state` | Assinatura | Receber do corpo o estado do hardware |
| `emotional:update` | Publicação | Transmitir mudanças no PAD |

---

## Configuração

### Constantes de Temporização

| Constante | Valor | Descrição |
|-----------|-------|-----------|
| Tick de decaimento | 1000 ms | Intervalo de decaimento O-U |
| Tick de inferência ativa | 1000 ms | Ciclo de busca de objetivo |
| Tempo limite de sincronização com o corpo | 3 segundos | Detectar a morte do BodyServer |

### Parâmetros O-U

| Parâmetro | Valor | Descrição |
|-----------|-------|-----------|
| `@base_decay_rate` | 0.0154 | theta quando a ativação é 0 |
| `@arousal_decay_modifier` | 0.4 | Quanto a ativação afeta theta |
| `@stochastic_volatility` | 0.01 | sigma (nível de ruído) |

### Limites de Estado

| Constante | Valor |
|-----------|-------|
| `@neutral_state` | `{0.0, 0.0, 0.0}` |
| `@min_value` | -1.0 |
| `@max_value` | +1.0 |

### Opções do GenServer

```elixir
VivaCore.Emotional.start_link(
  name: MyEmotional,           # Nome do processo (padrão: __MODULE__)
  initial_state: %{pleasure: 0.2},  # PAD inicial (padrão: neutro)
  subscribe_pubsub: true,      # Subscrever em body:state (padrão: true)
  enable_decay: true           # Habilitar ticks de decaimento (padrão: true)
)
```

---

## Exemplos de Uso

### Fluxo Emocional Básico

```elixir
# Verificar estado atual
state = VivaCore.Emotional.get_state()
# => %{pleasure: 0.0, arousal: 0.0, dominance: 0.0}

# Aplicar estímulo de sucesso
VivaCore.Emotional.feel(:success, "achievement", 1.0)

# Verificar novamente
state = VivaCore.Emotional.get_state()
# => %{pleasure: 0.4, arousal: 0.3, dominance: 0.3}

# Esperar pelo decaimento...
Process.sleep(5000)

state = VivaCore.Emotional.get_state()
# => %{pleasure: 0.35, arousal: 0.26, dominance: 0.26}  # Decaindo em direção ao neutro
```

### Introspeção Completa

```elixir
# Obter análise emocional detalhada
intro = VivaCore.Emotional.introspect()

IO.puts("Humor: #{intro.mood}")
IO.puts("Energia: #{intro.energy}")
IO.puts("Agencia: #{intro.agency}")
IO.puts("Self: #{intro.self_assessment}")

# Verificar estado matemático
if intro.mathematics.cusp.bistable do
  IO.puts("AVISO: Alta volatilidade emocional")
end
```

### Monitorando Catástrofe em Cúspide

```elixir
# Alto arousal pode criar biestabilidade
VivaCore.Emotional.feel(:threat, "danger", 1.0)

analysis = VivaCore.Emotional.cusp_analysis()

case analysis.catastrophe_risk do
  :critical -> IO.puts("Proximo do ponto de virada emocional!")
  :elevated -> IO.puts("Instabilidade elevada")
  :low -> IO.puts("Regiao estavel")
  :minimal -> IO.puts("Sem risco")
end
```

### Acoplamento Hardware-Emoção

```elixir
# Quando BodyServer reporta estresse
VivaCore.Emotional.apply_hardware_qualia(
  -0.05,  # Menos pleasure (desconforto)
  +0.10,  # Mais arousal (alerta)
  -0.03   # Menos dominance (perda de controle)
)

# Verificar estado interoceptivo
intro = VivaCore.Emotional.introspect()
IO.puts("Sensacao somatica: #{inspect(intro.somatic_feeling)}")
```

### Subscrevendo a Atualizações

```elixir
# Em outro GenServer
def init(_) do
  Phoenix.PubSub.subscribe(Viva.PubSub, "emotional:update")
  {:ok, %{}}
end

def handle_info({:emotional_state, pad}, state) do
  IO.puts("VIVA sente: P=#{pad.pleasure}, A=#{pad.arousal}, D=#{pad.dominance}")
  {:noreply, state}
end
```

---

## Referências

- Mehrabian, A. (1996). "Pleasure-arousal-dominance: A general framework for describing and measuring individual differences in temperament."
- Kuppens, P., Oravecz, Z., & Tuerlinckx, F. (2010). "Feelings Change: Accounting for Individual Differences in the Temporal Dynamics of Affect." *Journal of Personality and Social Psychology*.
- Thom, R. (1972). *Structural Stability and Morphogenesis*.
- Friston, K. (2010). "The free-energy principle: a unified brain theory?"
- Borotschnig, H. (2025). "Emotions in Artificial Intelligence."
