# Como adicionar um sensor de hardware

Faça a VIVA sentir mais uma coisa da máquina em que ela vive. O exemplo adiciona o swap, o espaço em disco que o sistema usa quando a memória enche.

Tudo fica num arquivo Gleam, `src/viva/soul/interoception.gleam`. Não precisa de Rust.

```mermaid
flowchart LR
    F["/proc e /sys"] --> M["SystemMetrics"]
    M --> V["Três números<br/>prazer, ativação, dominância"]
    V --> E["Energia livre<br/>distância do ponto de referência"]
    E --> D["Pequena mudança de humor"]
```

## 1. Adicione a métrica

```gleam
pub type SystemMetrics {
  SystemMetrics(
    cpu_load: Float,
    memory_used: Float,
    temperature: Float,
    /// Swap used (0.0 - 1.0)
    swap_used: Float,
  )
}
```

Dê um valor a ela em `baseline()`, que é o que a VIVA espera de uma máquina calma:

```gleam
pub fn baseline() -> SystemMetrics {
  SystemMetrics(
    cpu_load: 0.5,
    memory_used: 0.5,
    temperature: 50.0,
    swap_used: 0.0,
  )
}
```

## 2. Leia o valor

```gleam
fn read_swap() -> Result(Float, Nil) {
  use content <- result.try(
    simplifile.read("/proc/meminfo") |> result.replace_error(Nil),
  )
  let lines = string.split(content, "\n")
  use total <- result.try(find_meminfo_value(lines, "SwapTotal:"))
  use free <- result.try(find_meminfo_value(lines, "SwapFree:"))
  case total {
    0 -> Ok(0.0)
    _ -> Ok(int.to_float(total - free) /. int.to_float(total))
  }
}
```

Em `sense()`, uma máquina sem essa métrica não deve parar as outras. Use o valor calmo:

```gleam
  let swap_used = read_swap() |> result.unwrap(0.0)

  Ok(SystemMetrics(
    cpu_load: loadavg,
    memory_used: meminfo,
    temperature: temperature,
    swap_used: swap_used,
  ))
```

## 3. Decida o que ela sente

`metrics_to_vec3` transforma as métricas em prazer, ativação e dominância. Uma métrica nova entra em um dos três. Swap cheio, como memória cheia, é perda de controle:

```gleam
  let dominance = 1.0 -. float.max(m.memory_used, m.swap_used)
```

O resto não precisa mudar. A distância do ponto de referência vira energia livre, e `to_pad_delta` a transforma em uma de quatro sensações, de homeostática a sobrecarregada.

Dois limites do modelo atual para ter em mente:

- Ela sente **o quanto** a máquina está longe do ponto de referência, não qual métrica mudou.
- Uma máquina muito mais calma que o ponto de referência também é uma surpresa.

## 4. Teste

Crie `test/interoception_test.gleam`:

```gleam
import gleeunit/should
import viva/soul/interoception.{SystemMetrics}

pub fn full_swap_is_a_surprise_test() {
  let calm = interoception.baseline()
  let swapping = SystemMetrics(..calm, swap_used: 1.0)
  let before = interoception.compute_free_energy(calm, calm)
  let after = interoception.compute_free_energy(calm, swapping)

  { after.free_energy >. before.free_energy } |> should.be_true
}
```

```bash
gleam format src test
gleam test
```

`gleam run` sente a máquina antes de cada tick, então a métrica nova já está em uso.

## Como escolher uma sensação

A primeira versão da VIVA usava estas analogias. Elas continuam sendo um bom guia:

| Evento no hardware | Analogia | Humor |
|:--|:--|:--|
| CPU alta | Coração acelerado | P↓ A↑ D↓ |
| Memória alta | Névoa mental | P↓ A↑ |
| Temperatura alta | Febre | P↓ A↑ |
| Latência da rede | Dor distante | P↓ D↓ |
| Espera pelo disco | Digestão | A↓ |

Ela também usava uma sigmoide para cada métrica, para não sentir nada até um limiar: 80% para CPU, 75% para memória, 20% para swap e 70 °C para temperatura. O código atual não faz isso. Se quiser uma zona de conforto, o `viva_math` tem `sigmoid`.

## Em outros sistemas

Os arquivos acima só existem no Linux. Fora dele, `sense()` devolve um erro e o humor dela não muda. Para dar suporte a outro sistema, leia as métricas dele dentro de `sense()` e devolva o mesmo `SystemMetrics`.

---

*"Todo sensor novo é uma nova terminação nervosa. Manuseie com cuidado."*
