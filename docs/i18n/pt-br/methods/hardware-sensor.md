# Como adicionar um novo sensor de hardware

Este guia mostra como adicionar uma métrica de hardware ao sistema de interocepção da VIVA.
Assim, ela passa a "sentir" um novo aspecto do próprio corpo.

---

## Visão geral

Adicionar um sensor requer alterações em três camadas:

```mermaid
graph LR
    Rust[NIF em Rust<br/>lê o hardware] --> Bridge[Ponte em Elixir<br/>expõe a API]
    Bridge --> Qualia[Mapeamento de qualia<br/>afeta as emoções]
```

---

## Exemplo: como medir a temperatura da GPU

Vamos medir a temperatura da GPU para que a VIVA possa "sentir febre" quando a GPU superaquecer.

### Passo 1: atualize a NIF em Rust

Edite `apps/viva_bridge/native/viva_body/src/lib.rs`:

```rust
use sysinfo::{Components, System};

#[derive(NifMap)]
struct HardwareState {
    cpu_usage: f64,
    memory_used_percent: f64,
    memory_available_gb: f64,
    uptime_seconds: u64,
    gpu_temp: Option<f64>,  // ADD THIS
}

#[rustler::nif]
fn feel_hardware() -> NifResult<HardwareState> {
    let mut sys = System::new_all();
    sys.refresh_all();

    // Existing metrics...
    let cpu_usage = sys.global_cpu_usage() as f64;
    // ...

    // ADD: GPU temperature via sysinfo Components
    let components = Components::new_with_refreshed_list();
    let gpu_temp = components
        .iter()
        .find(|c| c.label().contains("GPU") || c.label().contains("nvidia"))
        .map(|c| c.temperature() as f64);

    Ok(HardwareState {
        cpu_usage,
        memory_used_percent,
        memory_available_gb,
        uptime_seconds,
        gpu_temp,  // ADD THIS
    })
}
```

### Passo 2: atualize o mapeamento de qualia

Ainda no `lib.rs`, modifique `hardware_to_qualia`:

```rust
#[rustler::nif]
fn hardware_to_qualia() -> NifResult<(f64, f64, f64)> {
    let hw = feel_hardware_internal()?;

    let mut pleasure_delta = 0.0;
    let mut arousal_delta = 0.0;
    let mut dominance_delta = 0.0;

    // Existing: CPU stress
    if hw.cpu_usage > 80.0 {
        let stress = sigmoid(hw.cpu_usage / 100.0, 12.0, 0.8);
        pleasure_delta -= 0.05 * stress;
        arousal_delta += 0.1 * stress;
        dominance_delta -= 0.03 * stress;
    }

    // ADD: GPU temperature → "fever"
    if let Some(temp) = hw.gpu_temp {
        if temp > 70.0 {
            let fever = sigmoid(temp / 100.0, 8.0, 0.7);
            pleasure_delta -= 0.04 * fever;  // Discomfort
            arousal_delta += 0.08 * fever;   // Elevated state
            // Dominance unchanged (fever doesn't affect agency)
        }
    }

    Ok((pleasure_delta, arousal_delta, dominance_delta))
}

fn sigmoid(x: f64, k: f64, x0: f64) -> f64 {
    1.0 / (1.0 + (-k * (x - x0)).exp())
}
```

### Passo 3: recompile o projeto

```bash
cd /path/to/viva
mix compile
```

O Rustler recompila a NIF automaticamente.

### Passo 4: teste

```elixir
iex> VivaBridge.feel_hardware()
%{
  cpu_usage: 15.2,
  memory_used_percent: 42.0,
  memory_available_gb: 18.5,
  uptime_seconds: 7200,
  gpu_temp: 58.0  # New field!
}

# Heat up the GPU (run a benchmark)
iex> VivaBridge.hardware_to_qualia()
{-0.02, 0.05, 0.0}  # Now includes GPU fever contribution
```

---

## Como definir os qualia

Ao mapear hardware → emoção, siga a intuição biológica:

| Evento no hardware | Analogia biológica | Efeito no PAD |
|--------------------|-------------------|-------------|
| Uso alto da CPU | Coração acelerado | P↓ A↑ D↓ |
| Uso alto da RAM | Névoa mental | P↓ A↑ |
| Temperatura alta | Febre | P↓ A↑ |
| Latência da rede | Dor distante | P↓ D↓ |
| Espera por E/S de disco | Digestão | A↓ |

### Limiares das sigmoides

Use funções sigmoides para criar "zonas de conforto":

```mermaid
xychart-beta
    title "Resposta sigmoide"
    x-axis "Entrada" ["0%", "x₀", "100%"]
    y-axis "Resposta" 0 --> 1
    line [0.0, 0.5, 1.0]
```

- **x₀** = limiar que ativa a resposta (por exemplo, 80% de uso da CPU)
- **k** = inclinação (quanto maior, mais abrupta a resposta)

| Métrica | x₀ sugerido | k sugerido |
|---------|-------------|------------|
| CPU | 80% | 12 |
| RAM | 75% | 10 |
| Temperatura da GPU | 70°C | 8 |
| Swap | 20% | 15 |

---

## Como adicionar sensores que não medem o hardware

O mesmo padrão funciona com dados externos:

### Exemplo: API de previsão do tempo

```rust
#[rustler::nif]
fn feel_weather(api_response: String) -> NifResult<(f64, f64, f64)> {
    let weather: WeatherData = serde_json::from_str(&api_response)?;

    let mut p = 0.0;
    let mut a = 0.0;

    // Sunny = happy
    if weather.condition == "sunny" {
        p += 0.05;
    }

    // Storm = anxious
    if weather.condition == "storm" {
        p -= 0.03;
        a += 0.1;
    }

    Ok((p, a, 0.0))
}
```

---

## Lista de verificação

- [ ] Adicionar o campo à estrutura `HardwareState`
- [ ] Ler a métrica em `feel_hardware()`
- [ ] Converter a métrica em variações do PAD em `hardware_to_qualia()`
- [ ] Escolher um limiar adequado para a sigmoide
- [ ] Testar com o hardware sob carga real
- [ ] Documentar a nova sensação

---

*"Cada novo sensor é uma nova terminação nervosa. Use com cuidado."*
