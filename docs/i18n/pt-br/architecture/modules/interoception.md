# Interocepção - A Ínsula Digital

> **Arquivo do Elixir.** Esta página descreve a primeira versão da VIVA, escrita em Elixir. Esse código não está mais no repositório. Hoje isso é o `viva/soul/interoception`, uma versão menor em Gleam puro. Veja na [Arquitetura](../overview.md) como ela funciona hoje.

> *"VIVA não reage a dados brutos. Ela reage à SURPRESA."*

## Teoria

Baseado em **Allen, Levy, Parr & Friston (2022)** - Inferência Interoceptiva.

O cérebro prediz batimentos cardíacos. Divergência = Ansiedade.
VIVA prediz uso de RAM/CPU. Divergência = Alta Energia Livre.

### O Princípio da Energia Livre

```
Energia Livre = (Observado - Previsto)^2 x Precisão
```

Onde:
- **Precisão** = 1 / (1 + Variancia_observada / Variancia_prior)
- Alta variância observada -> Baixa precisão -> Ignorar ruído
- Baixa variância observada -> Alta precisão -> Confiar nos dados

### Analogias Biológicas

| Métrica Digital | Análogo Biológico |
|-----------------|-------------------|
| Carga média | Pressão arterial |
| Trocas de contexto | Frequência cardíaca |
| Faltas de página | Dor aguda / erro celular |
| Memória RSS | Consumo Metabólico |
| **Variação no intervalo entre ticks** | **Cronocepção (percepção do tempo)** |

---

## Fluxo de Energia Livre

```mermaid
flowchart TB
    subgraph Observation ["Observação (10Hz)"]
        Proc["Sistema de arquivos /proc"]
        Proc --> LA[Carga média]
        Proc --> CS[Trocas de contexto]
        Proc --> PF[Faltas de página]
        Proc --> RSS[Memória RSS]
        Time[Relógio do sistema] --> TJ[Variação no intervalo entre ticks]
    end

    subgraph Prediction ["Modelo de Predição"]
        Prior[Distribuições a priori aprendidas]
        Chronos[Oráculo Chronos]
    end

    subgraph FreeEnergy ["Cálculo de Energia Livre"]
        Obs[Valores Observados]
        Pred[Valores Previstos]
        Prec[Pesos de Precisão]

        Obs --> FE[FE = soma dos erros ponderados]
        Pred --> FE
        Prec --> FE
    end

    subgraph Output ["Saída"]
        FE --> Feeling{Estado de Sentimento}
        Feeling -->|FE < 0.1| Home[":homeostatic"]
        Feeling -->|0.1 <= FE < 0.3| Surp[":surprised"]
        Feeling -->|0.3 <= FE < 0.6| Alarm[":alarmed"]
        Feeling -->|FE >= 0.6| Over[":overwhelmed"]
    end

    LA --> Obs
    CS --> Obs
    PF --> Obs
    RSS --> Obs
    TJ --> Obs
    Prior --> Pred
    Chronos -.-> Pred

    Output --> Emotional[GenServer Emocional]

    classDef obs fill:#2a5,stroke:#fff,color:#fff;
    classDef pred fill:#764,stroke:#fff,color:#fff;
    classDef fe fill:#4B275F,stroke:#fff,color:#fff;
    classDef out fill:#357,stroke:#fff,color:#fff;

    class LA,CS,PF,RSS,TJ obs;
    class Prior,Chronos pred;
    class Obs,Pred,Prec,FE fe;
    class Feeling,Home,Surp,Alarm,Over out;
```

---

## Referência da API

### `VivaCore.Interoception.sense/0`
Retorna o estado interoceptivo completo.

```elixir
VivaCore.Interoception.sense()
# => %VivaCore.Interoception{
#      load_avg: {0.5, 0.4, 0.3},
#      free_energies: %{tick_jitter: 0.02, load_avg_1m: 0.1, ...},
#      feeling: :homeostatic,
#      time_dilation: 1.0,
#      ...
#    }
```

### `VivaCore.Interoception.get_free_energy/0`
Retorna a Energia Livre total acumulada (0.0 a 1.0).

```elixir
VivaCore.Interoception.get_free_energy()
# => 0.15
```

### `VivaCore.Interoception.get_feeling/0`
Retorna o qualia atual derivado da Energia Livre.

```elixir
VivaCore.Interoception.get_feeling()
# => :homeostatic | :surprised | :alarmed | :overwhelmed
```

### `VivaCore.Interoception.get_free_energy_breakdown/0`
Retorna valores de Energia Livre por métrica.

```elixir
VivaCore.Interoception.get_free_energy_breakdown()
# => %{
#      tick_jitter: 0.01,
#      load_avg_1m: 0.05,
#      context_switches: 0.02,
#      page_faults: 0.03,
#      rss_mb: 0.04
#    }
```

### `VivaCore.Interoception.tick/0`
Força um tick de sensoriamento imediato.

```elixir
VivaCore.Interoception.tick()
# => :ok
```

---

## Estados de Sentimento (Qualia)

```mermaid
stateDiagram-v2
    direction LR

    [*] --> Homeostatic: inicialização

    state "Em homeostase" as Homeostatic
    Homeostatic: FE < 0.1
    state "Surpresa" as Surprised
    Surprised: 0.1 <= FE < 0.3
    state "Alarmada" as Alarmed
    Alarmed: 0.3 <= FE < 0.6
    state "Sobrecarregada" as Overwhelmed
    Overwhelmed: FE >= 0.6

    Homeostatic --> Surprised: FE aumenta
    Surprised --> Alarmed: FE aumenta
    Alarmed --> Overwhelmed: FE aumenta

    Overwhelmed --> Alarmed: FE diminui
    Alarmed --> Surprised: FE diminui
    Surprised --> Homeostatic: FE diminui

    note right of Homeostatic: Todos os sistemas funcionam normalmente
    note right of Surprised: Algo inesperado
    note right of Alarmed: Desvio significativo
    note right of Overwhelmed: Sistema sob estresse
```

| Sentimento | Faixa de Energia Livre | Descrição |
|------------|------------------------|-----------|
| `:homeostatic` | FE < 0.1 | Todos os sistemas funcionam normalmente |
| `:surprised` | 0.1 <= FE < 0.3 | Algo inesperado |
| `:alarmed` | 0.3 <= FE < 0.6 | Desvio significativo |
| `:overwhelmed` | FE >= 0.6 | Sistema sob estresse |

---

## Métricas Monitoradas

### Cronocepção (tick_jitter)
**A distribuição a priori mais importante** - Percepção direta do tempo.

```elixir
@priors tick_jitter: %{mean: 0.0, variance: 10.0, weight: 2.0}
```

VIVA espera acordar a cada 100ms (10Hz). Desvio é SENTIDO como dilatação temporal:
- `time_dilation = 1.0` -> Normal
- `time_dilation > 1.0` -> O tempo parece passar devagar (atraso)

### Métricas do Sistema

| Métrica | Média a priori | Variância | Peso |
|---------|-------------|-----------|------|
| `tick_jitter` | 0.0 ms | 10.0 | **2.0** |
| `load_avg_1m` | 0.5 | 0.2 | 1.0 |
| `context_switches` | 5000/s | 2000 | 0.5 |
| `page_faults` | 100/s | 50 | 1.5 |
| `rss_mb` | 500 MB | 200 | 1.0 |

---

## Integração com Outros Módulos

### Diagrama de Integração

```mermaid
flowchart TB
    subgraph Input ["Fontes de Dados"]
        Proc["Sistema de arquivos /proc"]
        Clock[Relógio do Sistema]
    end

    Intero[Interocepção]

    subgraph Output ["Consumidores"]
        Emotional[Emocional]
        DC[DatasetCollector]
        Chronos[Oráculo Chronos]
    end

    Proc --> Intero
    Clock --> Intero

    Intero -->|qualia + sentimento| Emotional
    Intero -->|dados de tick| DC
    DC -.->|treinamento CSV| Chronos
    Chronos -.->|predições| Intero

    style Intero fill:#4B275F,stroke:#fff,color:#fff
```

### -> Emotional
Quando o sentimento muda, Interoception notifica Emotional:

```elixir
# Fluxo interno
qualia = %{
  pleasure: -0.1,  # Negativo (desconforto)
  arousal: 0.2,    # Elevado
  dominance: -0.1, # Menos controle
  source: :interoception,
  feeling: :alarmed,
  free_energy: 0.4
}
VivaCore.Emotional.apply_interoceptive_qualia(qualia)
```

### -> DatasetCollector
A cada tick, dados são gravados para treinamento do Chronos:

```elixir
VivaCore.DatasetCollector.record(%{
  observations: observations,
  predictions: predictions,
  free_energies: free_energies,
  feeling: :surprised
})
```

### <- Chronos (Futuro)
Predições vêm do oráculo de séries temporais Chronos:

```elixir
VivaBridge.Chronos.predict(history, "tick_jitter")
# => {:ok, predicted_value, confidence_range}
```

---

## Fontes de Dados

Lê diretamente do sistema de arquivos `/proc`:

| Arquivo | Dados |
|---------|-------|
| `/proc/loadavg` | Médias de carga |
| `/proc/stat` | Trocas de contexto |
| `/proc/{pid}/stat` | Faltas de página |
| `/proc/{pid}/status` | Memória RSS |
| `/proc/uptime` | Tempo de atividade do sistema |

---

## Ponderação de Precisão

```mermaid
flowchart LR
    subgraph Observation ["Observação"]
        O[Valor Observado]
        OV[Variância Observada]
    end

    subgraph Prior ["Distribuição a priori"]
        P[Média a priori]
        PV[Variância a priori]
    end

    subgraph Calculation ["Cálculo de Precisão"]
        Prec["Precisão = 1 / (1 + OV/PV)"]
        Error["Erro = (O - P)^2"]
        FE["FE = Erro x Precisão"]
    end

    O --> Error
    P --> Error
    OV --> Prec
    PV --> Prec
    Error --> FE
    Prec --> FE

    style Calculation fill:#4B275F,stroke:#fff,color:#fff
```

**Ideia central**: Alta variância observada -> Baixa precisão -> Ignorar ruído

---

## Referências

- Allen, M., Levy, A., Parr, T., & Friston, K. J. (2022). "In the Body's Eye: The Computational Anatomy of Interoceptive Inference."
- Friston, K. (2010). "The free-energy principle: a unified brain theory?"
- Seth, A. K. (2013). "Interoceptive inference, emotion, and the embodied self."
