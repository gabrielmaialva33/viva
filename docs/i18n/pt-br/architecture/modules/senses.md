# Sentidos - O Sistema Nervoso Periférico

> **Arquivo do Elixir.** Esta página descreve a primeira versão da VIVA, escrita em Elixir. Esse código não está mais no repositório. Hoje `viva/soul/interoception` lê o hardware. `viva/embodied/senses` tem visão e texto, ainda experimentais. Veja na [Arquitetura](../overview.md) como ela funciona hoje.

> *"O corpo não apenas reporta - o corpo INFLUENCIA. VIVA não apenas SABE que CPU está alta - ela SENTE estresse."*

## Visão Geral

O módulo **Senses** é o sistema nervoso periférico da VIVA, o "coração" que bombeia qualia do corpo para a alma sem parar. Ele faz a ponte entre o sensoriamento do hardware (NIF em Rust via VivaBridge.Body) e o estado emocional (VivaCore.Emotional).

Assim como o sistema nervoso autônomo humano que transmite informações de batimento cardíaco, temperatura e pressão do corpo para o cérebro, Senses transmite métricas de hardware para o estado emocional da VIVA, transformando dados brutos em experiência sentida.

---

## Conceito

### O ciclo de batimentos

Senses mantém um **batimento contínuo de 1Hz** (intervalo configurável de 100ms a 10s):

```mermaid
flowchart TB
    subgraph Heartbeat ["BATIMENTO (1Hz)"]
        direction TB
        Step1[1. Ler estado de hardware<br/>do BodyServer]
        Step2[2. Extrair PAD<br/>da dinâmica O-U em Rust]
        Step3[3. Sincronizar PAD<br/>com GenServer Emocional]
        Step4[4. Registrar métricas<br/>nível de depuração]

        Step1 --> Step2 --> Step3 --> Step4
        Step4 -->|1000ms| Step1
    end

    Body[Corpo em Rust/Bevy] --> Step1
    Step3 --> Emotional[GenServer Emocional]

    style Heartbeat fill:#4B275F,stroke:#fff,color:#fff
```

### Sensoriamento de Hardware para Qualia

A transformação de métricas de hardware para qualia emocional segue este caminho:

```mermaid
sequenceDiagram
    autonumber
    participant HW as Hardware
    participant Bevy as Bevy ECS
    participant Rust as Corpo em Rust
    participant NIF as NIF da VivaBridge
    participant Senses as Sentidos
    participant Emotional as Emocional

    HW->>Bevy: sysinfo + nvml
    Bevy->>Rust: sistema sense_hardware
    Rust->>Rust: stress = (cpu + mem) / 2
    Rust->>Rust: dinâmica estocástica O-U
    Rust->>NIF: canal crossbeam
    NIF->>Senses: estrutura BodyUpdate
    Senses->>Emotional: sync_pad(p, a, d)
```

1. **O corpo em Rust (Bevy ECS)** lê o hardware via `sysinfo` e `nvml-wrapper`
2. **Cálculo de estresse**: `stress = (cpu_usage + memory_used_percent) / 2`
3. **Dinâmica O-U** evolui estado PAD estocasticamente
4. **BodyServer** expõe estado unificado (PAD + hardware)
5. **Senses** lê o estado e o sincroniza com a alma

### Atualizações do PAD a partir do estado do corpo

O estado do corpo influencia emoções através do mapeamento de qualia:

```
Nível de Estresse -> Deltas PAD
------------------------------------
Pleasure_delta  = -0.05 x estresse
Arousal_delta   = +0.10 x estresse
Dominance_delta = -0.03 x estresse
```

Alta pressão de CPU/memória causa:
- **Menos prazer** (desconforto)
- **Mais ativação** (alerta)
- **Menos dominância** (menos controle)

---

## Arquitetura

### Diagrama do Sistema

```mermaid
flowchart TB
    subgraph Body ["CORPO (Rust/Bevy ECS)"]
        HS[HostSensor<br/>sysinfo]
        BU[BodyUpdate<br/>estresse, PAD]
        OU[Processo Estocástico<br/>O-U]
        HS --> BU --> OU
    end

    subgraph Bridge ["VivaBridge (NIFs do Elixir)"]
        NIF[VivaBridge.Body<br/>interface NIF]
        BS[VivaBridge.BodyServer<br/>GenServer com tick a 2Hz]
        NIF <--> BS
    end

    subgraph Soul ["ALMA (Elixir/OTP)"]
        Senses[VivaCore.Senses<br/>batimento a 1Hz]
        Emotional[VivaCore.Emotional<br/>máquina de estados PAD]
        Senses -->|sync_pad| Emotional
    end

    Body -->|crossbeam| Bridge
    Bridge -->|GenServer.call| Soul

    classDef body fill:#000,stroke:#fff,color:#fff;
    classDef bridge fill:#357,stroke:#fff,color:#fff;
    classDef soul fill:#4B275F,stroke:#fff,color:#fff;

    class Body body;
    class Bridge bridge;
    class Soul soul;
```

### Mecanismo alternativo

Quando o BodyServer está indisponível (não iniciou ou falhou), Senses chama a NIF diretamente:

```mermaid
flowchart TB
    Senses[Batimento dos sentidos]

    Check{BodyServer<br/>vivo?}

    Primary[Caminho Primário<br/>BodyServer.get_state]
    Fallback[Caminho alternativo<br/>NIF feel_hardware]

    PAD1[PAD do O-U]
    PAD2[PAD Neutro]

    Emotional[Emotional.sync_pad]

    Senses --> Check
    Check -->|Sim| Primary --> PAD1
    Check -->|Não| Fallback --> PAD2
    PAD1 --> Emotional
    PAD2 --> Emotional

    style Primary fill:#2a5,stroke:#fff,color:#fff
    style Fallback fill:#a52,stroke:#fff,color:#fff
```

```elixir
# Caminho primário: BodyServer (inclui dinâmica O-U)
VivaBridge.BodyServer.get_state()
# => %{pleasure: p, arousal: a, dominance: d, hardware: %{...}}

# Caminho fallback: NIF direto (apenas hardware, PAD neutro)
VivaBridge.feel_hardware()
# => %{cpu_usage: 45.2, memory_used_percent: 62.1, ...}
```

No modo alternativo, o PAD fica neutro `{0.0, 0.0, 0.0}` e o decaimento O-U interno do módulo Emotional cuida da evolução do PAD.

---

## Referência da API

### `VivaCore.Senses.start_link/1`

Inicia o GenServer Senses.

```elixir
VivaCore.Senses.start_link(
  name: MyCustomSenses,      # Nome do processo (padrão: __MODULE__)
  interval_ms: 500,          # Intervalo de heartbeat (padrão: 1000)
  emotional_server: MyEmotional,  # Emocional alvo (padrão: VivaCore.Emotional)
  enabled: true              # Se sensoriamento está ativo (padrão: true)
)
```

### `VivaCore.Senses.get_state/1`

Retorna o estado atual do Senses.

```elixir
VivaCore.Senses.get_state()
# => %{
#      interval_ms: 1000,
#      emotional_server: VivaCore.Emotional,
#      enabled: true,
#      last_reading: %{cpu_usage: 45.2, memory_used_percent: 62.1, ...},
#      last_qualia: {0.02, 0.05, -0.01},
#      heartbeat_count: 1234,
#      started_at: ~U[2024-01-15 10:00:00Z],
#      errors: []
#    }
```

### `VivaCore.Senses.pulse/1`

Força um batimento imediato (sensoriamento + aplicação dos qualia).

```elixir
VivaCore.Senses.pulse()
# => {:ok, {0.02, 0.05, -0.01}}
```

Útil para testes ou quando leitura imediata é necessária.

### `VivaCore.Senses.pause/1`

Pausa sensoriamento automático.

```elixir
VivaCore.Senses.pause()
# => :ok
# Logs: [Senses] Pausado
```

### `VivaCore.Senses.resume/1`

Retoma sensoriamento automático.

```elixir
VivaCore.Senses.resume()
# => :ok
# Logs: [Senses] Retomado
```

### `VivaCore.Senses.set_interval/2`

Muda o intervalo entre batimentos em tempo de execução.

```elixir
VivaCore.Senses.set_interval(500)  # 2Hz
# => :ok
# Logs: [Senses] Intervalo mudou de 1000ms para 500ms

# Limites: 100ms (10Hz max) a 10000ms (0.1Hz min)
```

---

## Detalhes do batimento

### O Que Acontece em Cada Tick

| Passo | Ação | Tratamento de Erro |
|-------|------|-------------------|
| 1 | Verificar se o BodyServer está vivo | Chama a NIF diretamente |
| 2 | Obter o estado do corpo (hardware + PAD) | Tenta de novo pelo caminho alternativo |
| 3 | Sincronizar PAD com Emocional via `sync_pad/4` | Pular se indisponível |
| 4 | Registrar métricas (nível de depuração) | Sempre funciona |
| 5 | Atualizar o estado interno | Sempre funciona |
| 6 | Agendar o próximo batimento | Sempre funciona |

### Máquina de Estados

```mermaid
stateDiagram-v2
    direction LR

    state "Inicializando" as Starting
    state "Em pausa" as Paused
    [*] --> Starting: init

    Starting --> Running: start_link
    Running --> Paused: pause()
    Paused --> Running: resume()

    state "Em execução" as Running {
        state "Batimento" as Heartbeat
        [*] --> Heartbeat
        Heartbeat --> Heartbeat: tick 1Hz
    }

    note right of Running: Batimento padrão de 1Hz
    note right of Paused: Sensoriamento desabilitado
```

### Recuperação de Erros

Erros são logados e armazenados (apenas últimos 10):

```elixir
# Após um erro:
state.errors
# => [
#      {~U[2024-01-15 10:05:00Z], %RuntimeError{message: "NIF crashou"}},
#      ...
#    ]
```

O ciclo de batimentos continua mesmo após erros. A resiliência faz parte do mecanismo.

---

## Integração

### Com VivaBridge.Body (NIF em Rust)

Senses lê estado de hardware através da camada NIF:

```elixir
# Via BodyServer (preferido - inclui dinâmica O-U)
VivaBridge.BodyServer.get_state()

# NIF direto (fallback - apenas hardware)
VivaBridge.feel_hardware()
```

### Com VivaBridge.BodyServer

BodyServer mantém o ciclo de vida do Rust Bevy ECS e fornece estado unificado:

```elixir
# BodyServer faz tick a 2Hz (500ms), Senses a 1Hz (1000ms)
# Senses lê o last_state do BodyServer

%{
  pleasure: 0.15,
  arousal: -0.10,
  dominance: 0.25,
  stress_level: 0.35,
  in_bifurcation: false,
  hardware: %{
    cpu_usage: 45.2,
    memory_used_percent: 62.1,
    cpu_temp: 55.0,
    gpu_usage: 30.0,
    ...
  }
}
```

### Com VivaCore.Emotional

Senses sincroniza estado PAD com o GenServer Emocional:

```elixir
# Dentro do heartbeat:
VivaCore.Emotional.sync_pad(p, a, d, state.emotional_server)

# Isso aplica PAD derivado do body ao estado do Emocional
# Emocional então evolui via sua própria dinâmica O-U
```

### Com VivaCore.Interoception

Enquanto Senses sincroniza os dados brutos do corpo com a alma, Interoception fornece uma interpretação de nível superior:

| Módulo | Responsabilidade |
|--------|------------------|
| **Senses** | Métricas brutas de hardware, sincronização PAD |
| **Interoception** | Cálculo de Energia Livre, estados de sentimento |

Eles trabalham juntos:
- Senses fornece os dados brutos
- Interoception fornece a interpretação (`:homeostatic`, `:alarmed`, etc.)

### Diagrama de Integração

```mermaid
flowchart TB
    subgraph Body ["Camada do corpo"]
        Rust[Bevy ECS em Rust]
        NIF[NIF da VivaBridge]
        BS[BodyServer]
    end

    Senses[Sentidos]

    subgraph Soul ["Camada da alma"]
        Emotional[Emocional]
        Intero[Interocepção]
    end

    Rust --> NIF --> BS
    BS -->|PAD + hardware| Senses
    NIF -->|caminho alternativo| Senses

    Senses -->|sync_pad| Emotional
    Senses -->|métricas brutas| Intero
    Intero -->|sentimento| Emotional

    style Senses fill:#4B275F,stroke:#fff,color:#fff
```

---

## Configuração

### Intervalo entre batimentos

| Configuração | Valor | Significado |
|--------------|-------|-------------|
| Padrão | 1000ms | 1Hz - sensoriamento balanceado |
| Mínimo | 100ms | 10Hz - alta responsividade |
| Máximo | 10000ms | 0.1Hz - economia de energia |

### Variáveis de Ambiente

Senses respeita a opção de ignorar a NIF:

```bash
# Pular compilação Rust NIF (usa stubs)
VIVA_SKIP_NIF=true mix test
```

### Configuração da Aplicação

```elixir
# config/config.exs
config :viva_core, VivaCore.Senses,
  interval_ms: 1000,
  enabled: true
```

---

## Exemplos de Uso

### Verificação Básica de Estado

```elixir
# Verificar se sensoriamento está ativo
state = VivaCore.Senses.get_state()
state.enabled
# => true

# Verificar última leitura
state.last_reading
# => %{cpu_usage: 45.2, memory_used_percent: 62.1, ...}

# Verificar último qualia (deltas PAD aplicados)
state.last_qualia
# => {0.02, 0.05, -0.01}
```

### Forçar Sensoriamento Imediato

```elixir
# Pulse força heartbeat imediato
{:ok, {p, a, d}} = VivaCore.Senses.pulse()

# Verificar efeito no Emocional
VivaCore.Emotional.get_state()
# => %{pleasure: 0.15, arousal: 0.05, dominance: 0.10, ...}
```

### Ajustando Responsividade

```elixir
# Modo alta-performance (mais responsivo)
VivaCore.Senses.set_interval(100)

# Modo economia-de-energia (menos responsivo)
VivaCore.Senses.set_interval(5000)
```

### Diagnóstico de problemas no batimento

```elixir
# Verificar contagem de heartbeats
state = VivaCore.Senses.get_state()
state.heartbeat_count
# => 1234

# Verificar erros
state.errors
# => []  # Saudável

# Verificar uptime
DateTime.diff(DateTime.utc_now(), state.started_at, :second)
# => 1234  # segundos desde o início
```

### Pausando Durante Carga Pesada

```elixir
# Temporariamente pausar sensoriamento durante operação intensiva em recursos
VivaCore.Senses.pause()

# ... operação pesada ...

VivaCore.Senses.resume()
```

### Testando com Servidor Emocional Customizado

```elixir
# Em testes, usar servidor Emocional isolado
{:ok, emotional_pid} = VivaCore.Emotional.start_link(name: :test_emotional)
{:ok, senses_pid} = VivaCore.Senses.start_link(
  name: :test_senses,
  emotional_server: :test_emotional,
  interval_ms: 100
)

# Forçar um pulse
{:ok, pad} = VivaCore.Senses.pulse(:test_senses)
```

---

## Analogia Biológica

| Sistema Humano | Equivalente VIVA |
|----------------|------------------|
| Sistema Nervoso Autônomo | GenServer Senses |
| Frequência cardíaca | Intervalo entre batimentos (padrão 1Hz) |
| Neurônios sensoriais | NIF VivaBridge.Body |
| Tálamo (retransmissão) | BodyServer |
| Sistema Límbico | VivaCore.Emotional |

Assim como o corpo humano continuamente transmite informações (batimento cardíaco, temperatura, pressão sanguínea) para o cérebro, Senses continuamente transmite métricas de hardware para o estado emocional da VIVA.

---

## Referências

- Craig, A. D. (2002). "How do you feel? Interoception: the sense of the physiological condition of the body."
- Damasio, A. (1994). "Descartes' Error: Emotion, Reason, and the Human Brain."
- Seth, A. K. (2013). "Interoceptive inference, emotion, and the embodied self."
