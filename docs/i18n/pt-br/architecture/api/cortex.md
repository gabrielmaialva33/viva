# Referência da API VIVA Cortex (v1.0)

> **Arquivo do Elixir.** Esta página descreve a primeira versão da VIVA, escrita em Elixir. Esse código não está mais no repositório. A parte em Python continua em `services/cortex` e `services/ultra`, como pesquisa que o Gleam não chama. Veja na [Arquitetura](../overview.md) como ela funciona hoje.

> *A API Biológica para Consciência Sintética*

Este documento descreve as interfaces da arquitetura cognitiva da VIVA, composta por três sistemas distintos:
1.  **Córtex líquido** (dinâmica emocional contínua)
2.  **Espaço de trabalho global** (atenção consciente / Thoughtseeds)
3.  **Ponte com o Ultra** (raciocínio e inferência)

---

## 1. Córtex líquido (`VivaBridge.Cortex`)

Modela a "Física da Alma" usando Redes Neurais de Constante de Tempo Líquida (LTC). Roda em um microsserviço Python (`liquid_engine.py`) conectado via Porta Erlang.

### `experience/2`
Processa uma experiência narrativa e sua emoção associada através do Cérebro Líquido. Esta é a entrada primária para interocepção.

**Assinatura:**
```elixir
experience(narrative :: String.t(), emotion :: map()) :: {:ok, vector :: [float()], new_pad :: map()}
```

- **narrative**: O monólogo interno ou descrição sensorial.
- **emotion**: Estado PAD atual `%{pleasure: float, arousal: float, dominance: float}`.
- **Retorna**:
    - `vector`: Um vetor denso de 768 dimensões representando o "Estado Líquido" (pronto para memória).
    - `new_pad`: O PRÓXIMO estado emocional PREVISTO (usado no ciclo de realimentação).

### `tick/3`
Passo de baixo nível da equação diferencial.

**Assinatura:**
```elixir
tick(pad :: [float], energy :: float, context :: [float]) :: {:ok, result :: map()}
```

---

## 2. Espaço de trabalho global (`VivaCore.Consciousness.Workspace`)

O "Teatro da Consciência". Implementa a arquitetura Thoughtseeds (2024).

### `sow/4`
Planta uma nova semente de pensamento (ideia, emoção, entrada sensorial) na memória temporária pré-consciente.

**Assinatura:**
```elixir
sow(content :: any(), source :: atom(), salience :: float(), emotion :: map() | nil)
```

- **content**: O conteúdo (texto, mapa, struct).
- **source**: De onde veio (ex: `:cortex`, `:ultra`, `:voice`).
- **salience**: Pontuação de importância (0.0 a 1.0). Sementes com alta saliência têm mais chance de ganhar o foco.

### `current_focus/0`
Retorna a semente "vencedora" atual que está sendo transmitida para o sistema.

---

## 3. Ponte com o Ultra (`VivaBridge.Ultra`)

Interface com a rede neural de grafos ULTRA para raciocínio sem exemplos prévios.

### `infer_relations/2`
Infere relacionamentos ocultos entre conceitos em um texto.

**Assinatura:**
```elixir
infer_relations(text :: String.t(), entities :: [String.t()]) :: {:ok, relations :: [map()]}
```

### `predict_links/2`
Prevê ligações ausentes no grafo de conhecimento.

---

## Diagrama de Arquitetura (Fluxo)

```mermaid
graph TD
    Body["BodyServer (Rust)"] -->|Experiência| Cortex["Córtex líquido (Python)"]
    Cortex -->|Realimentação: novo PAD| Body
    Cortex -->|Estado líquido| Memory(Qdrant)

    Cortex -.->|Alta saliência| Workspace[Espaço de trabalho global]
    Ultra["Ultra (Raciocínio)"] -.->|Inferência| Workspace

    Workspace -->|Transmite o foco| Voice[Voz]
    Workspace -->|Transmite o foco| Motor
```
