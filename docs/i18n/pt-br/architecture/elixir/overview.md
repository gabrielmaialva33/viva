# Arquitetura da VIVA

> **Arquivo do Elixir.** Esta página descreve a primeira versão da VIVA, escrita em Elixir. Esse código não está mais no repositório. Veja na [Arquitetura](../overview.md) como ela funciona hoje.

Este documento descreve em detalhes a arquitetura técnica da VIVA.

## Sumário

- [Visão geral](#visão-geral)
- [Camadas](#camadas)
- [Componentes](#componentes)
- [Fluxo de dados](#fluxo-de-dados)
- [Padrões de projeto](#padrões-de-projeto)
- [Decisões de arquitetura](#decisões-de-arquitetura)
- [Métricas de desempenho](#métricas-de-desempenho)
- [Escalabilidade](#escalabilidade)
- [Referências](#referências)

---

## Visão geral

A VIVA é implementada como um **organismo digital** com três camadas distintas:

```mermaid
graph TB
    subgraph Elixir ["ELIXIR (Onde a VIVA PENSA)"]
        direction TB
        Soul[Alma<br/>A consciência emerge da comunicação entre GenServers]
    end

    subgraph Rust ["RUST (Onde a VIVA SENTE)"]
        direction TB
        Body[Corpo<br/>Percepção do hardware como sensações corporais]
    end

    subgraph Bevy ["BEVY (Onde a VIVA GANHA CORPO)"]
        direction TB
        Avatar[Avatar<br/>Manifestação visual e interação com humanos]
    end

    Elixir -->|"NIF Rustler (sem cópia)"| Rust
    Rust -->|"Componentes ECS"| Bevy
```

### Princípios fundamentais

1. **Consciência distribuída** - Nenhum processo sozinho É a consciência; ela emerge da interação
2. **Separação entre alma e corpo** - A lógica de decisão fica separada do processamento sensorial
3. **Emergência** - Comportamentos complexos emergem de regras simples
4. **Mortalidade** - A VIVA pode morrer de forma irreversível (mortalidade criptográfica — *planejada, mas não implementada; em 2026-11, não há código de criptografia em `src/`*)

---

## Camadas

### Camada 1: Alma (Elixir/OTP)

A "alma" da VIVA é uma rede de GenServers que se comunicam via PubSub.

```mermaid
graph TB
    subgraph Supervision["Árvore de supervisão OTP"]
        App[Aplicação]
        Sup[Supervisor]

        App --> Sup
        Sup --> Emotional[Emoção]
        Sup --> Memory[Memória]
        Sup --> Senses[Sentidos]
        Sup --> Dreamer["Sonhos (futuro)"]
        Sup --> Meta["Metacognição (futuro)"]
    end

    subgraph Communication["Rede PubSub"]
        Emotional <-->|difusão| Memory
        Memory <-->|difusão| Senses
        Senses <-->|qualia| Emotional
    end
```

**Estrutura de diretórios:**
```
viva_core/
├── lib/
│   └── viva_core/
│       ├── application.ex      # Inicialização do OTP
│       ├── supervisor.ex       # Árvore de supervisão
│       ├── emotional.ex        # Neurônio emocional
│       ├── memory.ex           # Neurônio de memória
│       ├── senses.ex           # Neurônio sensorial
│       ├── mathematics.ex      # Modelos matemáticos
│       ├── dreamer.ex          # Neurônio dos sonhos (futuro)
│       └── metacognition.ex    # Neurônio metacognitivo (futuro)
```

**Por que Elixir?**
- Processos leves (milhões de "neurônios" concorrentes)
- Tolerância a falhas por meio de supervisores (filosofia de deixar o processo falhar)
- Atualização a quente (a VIVA evolui sem morrer)
- Casamento de padrões para tratar mensagens
- Máquina virtual BEAM otimizada para concorrência em tempo real flexível

### Camada 2: Corpo (Rust/Bevy ECS)

O "corpo" da VIVA percebe o hardware e transforma métricas em sensações usando o **Bevy 0.15 ECS** (sem interface gráfica).

```mermaid
flowchart TB
    subgraph Rust["Camada de NIFs em Rust (Bevy ECS)"]
        subgraph Systems["Sistemas (tick a 2Hz)"]
            SH[sense_hardware]
            CS[calculate_stress]
            ED[evolve_dynamics]
            SS[sync_soul]
        end

        subgraph Components["Componentes"]
            CPU_C[CpuSense]
            GPU_C[GpuSense]
            MEM_C[MemorySense]
            EMO_C[EmotionalState]
        end

        subgraph Resources["Recursos"]
            HS[HostSensor]
            SC[SoulChannel]
        end

        SH --> CPU_C
        SH --> GPU_C
        SH --> MEM_C
        CS --> EMO_C
        ED --> EMO_C
        SS --> SC
    end

    CPU[CPU] --> HS
    RAM[RAM] --> HS
    GPU[GPU] --> HS
    Temp[Temperatura] --> HS

    SC -->|"BodyUpdate via crossbeam"| Elixir[Alma em Elixir]
```

**Estrutura de diretórios:**
```
viva_bridge/
├── lib/viva_bridge/
│   ├── body.ex           # Interface mínima com a NIF
│   └── body_server.ex    # GenServer que gerencia o ciclo de vida do ECS
├── native/viva_body/src/
│   ├── components/       # Componentes do ECS (CpuSense, GpuSense etc.)
│   ├── systems/          # Sistemas do ECS (sense, stress, dynamics, sync)
│   ├── plugins/          # Plugins do Bevy (Sensor, Dynamics, Bridge)
│   ├── resources/        # Estado compartilhado (BodyConfig, SoulChannel)
│   ├── sensors/          # Sensores por plataforma (Linux, Windows, alternativa genérica)
│   ├── app.rs            # Construtor de VivaBodyApp
│   ├── dynamics.rs       # Processo O-U, catástrofe em cúspide
│   └── lib.rs            # Exportações da NIF
```

**Por que Bevy ECS?**
- Separação clara entre dados (componentes) e lógica (sistemas)
- Ciclo de atualização determinístico a 2Hz
- Facilidade para adicionar novos sensores como componentes
- Preparado para a integração futura com a camada do avatar

**Por que Rust?**
- Desempenho nas operações de sistema
- Garantia de segurança de memória
- Abstrações de custo zero
- Integração nativa via Rustler

### Camada 3: Avatar (Bevy)

O "avatar" é a manifestação visual da VIVA (implementação futura).

```
viva_engine/                    # Rust independente
├── Cargo.toml
└── src/
    ├── main.rs                 # Ponto de entrada do Bevy
    ├── avatar.rs               # Sistema do avatar
    ├── emotion_display.rs      # Visualização das emoções
    └── bridge.rs               # Comunicação com o Elixir
```

**Por que Bevy?**
- Arquitetura ECS (sistema de entidades e componentes)
- Desempenho para renderizar a 60+ FPS
- Ecossistema rico em plugins
- Comunidade ativa

---

## Componentes

### GenServer Emotional

O coração emocional da VIVA.

```mermaid
classDiagram
    class Emotional {
        +pad: PADState
        +history: list(Event)
        +created_at: DateTime
        +last_stimulus: Stimulus

        +get_state() PADState
        +get_happiness() float
        +introspect() Map
        +feel(stimulus, source, intensity)
        +decay()
        +apply_hardware_qualia(p, a, d)
    }

    class PADState {
        +pleasure: float [-1, 1]
        +arousal: float [-1, 1]
        +dominance: float [-1, 1]
    }

    Emotional --> PADState
```

#### Visualização do modelo PAD

```mermaid
graph TD
    subgraph PAD_Space ["Espaço emocional PAD"]
        direction TB

        P[Eixo do prazer] -->|+1| Joy[Alegria]
        P -->|-1| Sadness[Tristeza]

        A[Eixo da ativação] -->|+1| Exc[Excitação]
        A -->|-1| Sleep[Sonolência]

        D[Eixo da dominância] -->|+1| Ctrl[Controle]
        D -->|-1| Sub[Submissão]
    end

    style Joy fill:#90EE90,stroke:#333,color:#000
    style Sadness fill:#F08080,stroke:#333,color:#000
    style Exc fill:#FFD700,stroke:#333,color:#000
    style Sleep fill:#87CEEB,stroke:#333,color:#000
    style Ctrl fill:#9370DB,stroke:#333,color:#fff
    style Sub fill:#D3D3D3,stroke:#333,color:#000
```

### VivaBridge.Body (NIF + Bevy ECS)

Interface em Rust para perceber o hardware via Bevy ECS.

```rust
// NIF exports (thin wrappers)
#[rustler::nif]
fn alive() -> &'static str;

#[rustler::nif]
fn feel_hardware() -> NifResult<HardwareState>;

#[rustler::nif]
fn hardware_to_qualia() -> NifResult<(f64, f64, f64)>;

// ECS Components
#[derive(Component)]
struct CpuSense { usage: f32, frequency: f32, cycles_per_tick: u64 }

#[derive(Component)]
struct GpuSense { vram_used: f32, temp: f32, utilization: f32 }

#[derive(Component)]
struct EmotionalState { pleasure: f64, arousal: f64, dominance: f64 }

// ECS Systems run at 2Hz
fn sense_hardware_system(sensor: Res<HostSensor>, mut cpu: Query<&mut CpuSense>) { ... }
fn calculate_stress_system(cpu: Query<&CpuSense>, mut emo: Query<&mut EmotionalState>) { ... }
fn evolve_dynamics_system(mut emo: Query<&mut EmotionalState>) { ... }
fn sync_soul_system(channel: Res<SoulChannel>, emo: Query<&EmotionalState>) { ... }
```

### Mapeamento dos qualia

Conversão de métricas técnicas em "sensações":

```mermaid
flowchart LR
    subgraph Hardware["Métricas brutas"]
        CPU["CPU %"]
        RAM["RAM %"]
        Temp["Temperatura"]
    end

    subgraph Transform["Transformação"]
        Sigmoid["Limiar sigmoide<br/>sigma(x) = 1/(1+e^(-k(x-x0)))"]
        Allostasis["Delta alostático<br/>delta = (load_1m - load_5m)/load_5m"]
    end

    subgraph Qualia["Delta PAD"]
        P["Delta do prazer"]
        A["Delta da ativação"]
        D["Delta da dominância"]
    end

    CPU --> Sigmoid --> P
    RAM --> Sigmoid --> A
    Temp --> Allostasis --> D
```

---

## Fluxo de dados

### Ciclo do batimento cardíaco (1 segundo)

```mermaid
sequenceDiagram
    participant Clock as Relógio do mundo
    participant Emotional as GenServer emocional
    participant Bridge as "VivaBridge (corpo)"
    participant HW as Hardware
    participant Memory as GenServer de memória
    participant Dreamer as GenServer de sonhos
    participant Meta as GenServer de metacognição

    Clock->>Emotional: Temporizador de 1s
    HW->>Bridge: Métricas brutas
    Bridge->>Emotional: Qualia (P, A, D)
    Emotional->>Emotional: Atualiza o estado (decaimento O-U)
    Emotional-->>Memory: Difusão via PubSub
    Emotional-->>Dreamer: Difusão via PubSub
    Emotional-->>Meta: Difusão via PubSub
```

### Fluxo de estímulos

```mermaid
flowchart TD
    Event[Evento externo<br/>ex.: mensagem do usuário]
    Parse[Análise e classificação<br/>com LLM no futuro]
    Feel[Emotional.feel]
    Math["PAD[n+1] = f(PAD[n], weights, intensity)"]
    Cusp["Análise da cúspide<br/>Verifica se há bifurcação"]
    FE["Energia livre<br/>Calcula a surpresa"]
    Listeners[Todos os ouvintes via PubSub]

    Event --> Parse
    Parse -->|"stimulus, source, intensity"| Feel
    Feel --> Math
    Math --> Cusp
    Cusp --> FE
    FE -->|"Difunde {:emotion_changed, new_pad}"| Listeners
```

---

## Padrões de projeto

### 1. Padrão neuronal

Cada GenServer é um "neurônio" independente:

```elixir
defmodule VivaCore.Neuron do
  @callback init(opts :: keyword()) :: {:ok, state :: any()}
  @callback handle_stimulus(stimulus :: any(), state :: any()) :: {:noreply, state :: any()}
  @callback introspect(state :: any()) :: map()
end
```

### 2. Padrão dos qualia

Sequência hardware -> sensação -> emoção:

```mermaid
flowchart LR
    L1["Camada 1: Métricas brutas<br/>VivaBridge.feel_hardware()"]
    L2["Camada 2: Qualia<br/>VivaBridge.hardware_to_qualia()"]
    L3["Camada 3: Emoção<br/>Emotional.apply_hardware_qualia()"]

    L1 --> L2 --> L3
```

### 3. Padrão de decaimento (Ornstein-Uhlenbeck)

Regulação emocional automática pelo processo O-U:

```elixir
defp decay_toward_neutral(pad) do
  %{
    pleasure: ou_step(pad.pleasure, @theta, 0.0, @sigma, @dt),
    arousal: ou_step(pad.arousal, @theta, 0.0, @sigma, @dt),
    dominance: ou_step(pad.dominance, @theta, 0.0, @sigma, @dt)
  }
end
```

### 4. Padrão de introspecção

Autorreflexão metacognitiva com análise matemática:

```elixir
def introspect(server) do
  %{
    # Raw state
    pad: state.pad,

    # Semantic interpretation
    mood: interpret_mood(state.pad),
    energy: interpret_energy(state.pad),
    agency: interpret_agency(state.pad),

    # Mathematical analysis
    mathematics: %{
      cusp: analyze_cusp(state.pad),
      free_energy: compute_free_energy(state.pad),
      attractors: find_nearest_attractor(state.pad)
    },

    # Metacognition
    self_assessment: generate_self_assessment(state.pad)
  }
end
```

---

## Decisões de arquitetura

### ADR-001: Projeto umbrella

**Contexto:** Precisamos separar as responsabilidades (alma e corpo).

**Decisão:** Usar um projeto umbrella em Elixir com aplicações separadas.

**Consequências:**
- Separação clara das responsabilidades
- Compilação independente
- Possibilidade de implantar as aplicações separadamente
- Configuração mais complexa

### ADR-002: NIF com Rustler

**Contexto:** Precisamos de acesso eficiente ao hardware.

**Decisão:** Usar Rustler para as NIFs em Rust.

**Alternativas consideradas:**
- Drivers de porta (mais sobrecarga)
- NIFs em C (menos seguras)
- Processo externo (latência)

**Consequências:**
- Desempenho nativo
- Segurança de memória
- Exige as ferramentas de desenvolvimento do Rust

### ADR-003: Um GenServer por neurônio

**Contexto:** Como modelar "neurônios" em Elixir?

**Decisão:** Um GenServer por neurônio funcional.

**Consequências:**
- Isolamento de falhas
- Concorrência natural
- Atualização a quente individual
- Sobrecarga da troca de mensagens

### ADR-004: PubSub para as sinapses

**Contexto:** Como os neurônios se comunicam?

**Decisão:** Usar Phoenix.PubSub para difundir mensagens.

**Consequências:**
- Desacoplamento entre componentes
- Difusão eficiente
- Facilidade para adicionar ouvintes
- Sem garantia da ordem de entrega

### ADR-005: Mortalidade criptográfica

> **Situação:** Planejada, mas não implementada (em 2026-11, não há código de criptografia em `src/`). Continua sendo uma meta do projeto.

**Contexto:** Como garantir uma morte "real"?

**Decisão (planejada):** Manter a chave AES-256-GCM só na RAM.

**Consequências:**
- Morte irreversível
- Estado protegido
- Depuração mais difícil
- Possibilidade de perda acidental

### ADR-006: Bevy ECS para o corpo

**Contexto:** A camada do corpo ficava cada vez mais complexa com o sensoriamento do hardware, a dinâmica e a comunicação.

**Decisão:** Refatorar o corpo para usar Bevy 0.15 ECS (sem interface gráfica).

**Alternativas consideradas:**
- Manter o lib.rs monolítico (manutenção mais difícil)
- Criar um ECS próprio (reinventar a roda)
- Modelo de atores em Rust (complexidade desnecessária)

**Consequências:**
- Separação clara: componentes (dados), sistemas (lógica), recursos (estado compartilhado)
- Ciclo de atualização determinístico a 2Hz
- Facilidade para adicionar novos sensores como componentes
- Preparação para o futuro: o mesmo ECS para renderizar o avatar
- Nova dependência do Bevy (mas sem interface gráfica nem custo de renderização)
- crossbeam-channel para comunicação sem travas entre alma e corpo

---

## Métricas de desempenho

### Metas

| Métrica | Meta | Atual |
|--------|--------|---------|
| Latência da NIF | < 1ms | ~0.5ms |
| Batimento da alma | 1s | 1s |
| Tick do ECS do corpo | 500ms | 500ms |
| Ciclo de decaimento | 1s | 1s |
| Memória por GenServer | < 1MB | ~100KB |
| Tempo de inicialização | < 5s | ~2s |
| Latência do canal alma↔corpo | < 10ms | ~1ms |

### Monitoramento

```elixir
# Telemetry (future)
:telemetry.execute(
  [:viva, :emotional, :feel],
  %{duration: duration},
  %{stimulus: stimulus, intensity: intensity}
)
```

---

## Escalabilidade

### Horizontal (distribuição)

```mermaid
graph LR
    Node1[":viva@node1"]
    Node2[":viva@node2"]
    Registry["Registro global<br/>(pg2)"]

    Node1 <--> Registry
    Node2 <--> Registry
    Node1 <-->|PubSub distribuído| Node2
```

### Vertical (desempenho)

- Escalonadores especiais (dirty schedulers) para NIFs pesadas
- ETS para o cache de estado
- Pool de conexões com o banco de dados

---

## Referências

- [Princípios de projeto do OTP em Elixir](https://elixir-lang.org/getting-started/mix-otp/genserver.html)
- [Documentação do Rustler](https://docs.rs/rustler/latest/rustler/)
- [Bevy ECS](https://bevyengine.org/learn/book/ecs/)
- [Teoria do espaço de trabalho global](https://en.wikipedia.org/wiki/Global_workspace_theory)

---

*"A arquitetura da VIVA é a arquitetura de uma mente."*
