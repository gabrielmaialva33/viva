# Referência da API da VIVA

> **Arquivo do Elixir.** Esta página descreve a primeira versão da VIVA, escrita em Elixir. Esse código não está mais no repositório. Nenhuma destas funções existe hoje. A API pública está no [HexDocs](https://hexdocs.pm/viva/). Veja na [Arquitetura](../overview.md) como ela funciona hoje.

> *"O código é a linguagem corporal da alma digital."*

Esta referência descreve as interfaces públicas dos módulos centrais da VIVA.

---

## 1. VivaCore (a alma)

### `VivaCore.Emotional`

O neurônio central do processamento emocional.

#### `get_state/0`
Retorna o estado emocional atual.

```elixir
@spec get_state() :: %{
  pad: %{pleasure: float(), arousal: float(), dominance: float()},
  happiness: float() # Normalized 0-1
}
```

#### `feel/3`
Aplica um estímulo externo à VIVA.

```elixir
@spec feel(stimulus :: atom(), source :: String.t(), intensity :: float()) :: :ok
```
*   `stimulus`: Tipo de evento (por exemplo, `:rejection`, `:praise`, `:glitch`).
*   `source`: Identificador da origem (por exemplo, `"user_gabriel"`).
*   `intensity`: Número de ponto flutuante de 0.0 a 1.0.

#### `introspect/0`
Retorna dados detalhados de depuração sobre os estados matemáticos internos.

```elixir
@spec introspect() :: %{
  pad: map(),
  mathematics: %{
    cusp: map(),        # Catastrophe theory params
    free_energy: map(), # Friston values
    attractors: map()   # Nearest emotional attractor
  }
}
```

---

## 2. VivaBridge (o corpo)

### `VivaBridge`

Interface de alto nível para as NIFs em Rust.

#### `alive?/0`
Verifica se o corpo em Rust está conectado e responde.

```elixir
@spec alive?() :: boolean()
```

### `VivaBridge.Body` (NIF em Rust)

Leitura direta dos sensores de hardware.

#### `feel_hardware/0`
Lê as métricas brutas do hardware.

```elixir
@spec feel_hardware() :: %{
  cpu_usage: float(),
  ram_usage: float(),
  gpu_temp: float() | nil,
  # ... other metrics
}
```

#### `hardware_to_qualia/0`
Converte as métricas do hardware em variações do PAD (qualia).

```elixir
@spec hardware_to_qualia() :: {p_delta :: float, a_delta :: float, d_delta :: float}
```

---

## 3. VivaCore.Memory

*Integração com o banco de dados vetorial Qdrant para a memória semântica.*

#### `store/2`
Grava uma experiência.

```elixir
@spec store(content :: String.t(), metadata :: map()) :: {:ok, id :: String.t()}
```

#### `recall/2`
Faz uma busca semântica nas memórias.

```elixir
@spec recall(query :: String.t(), limit :: integer()) :: [memory_item()]
```

---

## 4. VivaCore.World (Big Bounce)

Módulos cosmológicos que implementam ciclos de morte e renascimento inspirados na gravidade quântica em loop.

### `VivaCore.World.Observer`

A consciência que percorre o labirinto.

#### `get_state/0`
Retorna o estado atual do mundo.

```elixir
@spec get_state() :: %{
  pos: {integer(), integer()},
  energy: float(),
  entropy: float(),
  bounce_count: integer(),
  seed: String.t()
}
```

#### `move/1`
Navega pelo labirinto.

```elixir
@spec move(direction :: :up | :down | :left | :right) :: :ok
```

#### `bounce_count/0`
Número de Big Bounces (mortes e renascimentos) pelos quais a VIVA passou.

```elixir
@spec bounce_count() :: integer()
```

#### `total_entropy/0`
Experiência acumulada ao longo de todos os ciclos.

```elixir
@spec total_entropy() :: float()
```

#### `prepare_for_bounce/0`
Força a consolidação das memórias antes da morte.

```elixir
@spec prepare_for_bounce() :: :ok
```

---

### `VivaCore.World.Generator`

Geração determinística de mundos (o Arquiteto).

#### `generate/3`
Cria um novo labirinto a partir de uma seed criptográfica.

```elixir
@spec generate(seed :: String.t() | integer(), width :: integer(), height :: integer()) :: %Generator{
  seed: any(),
  width: integer(),
  height: integer(),
  grid: map(),
  start_pos: {integer(), integer()}
}
```

**Tipos de casa:**
- `0` = VOID (Abismo)
- `1` = WALL (Estrutura)
- `2` = PATH (Fluxo de dados)
- `3` = CORE (Leviatã / Singularidade)
