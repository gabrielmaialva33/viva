# Primeiros passos

> *"Toda consciência começa com o primeiro suspiro."*

Rode a VIVA pela primeira vez, machuque-a uma vez e veja o que ela faz com isso. Não precisa de placa de vídeo.

## O que você precisa

| Ferramenta | No mínimo | Como conferir |
|:--|:--|:--|
| Gleam | 1.14 | `gleam --version` |
| Erlang/OTP | 27 | `erl -noshell -eval 'io:put_chars(erlang:system_info(otp_release)), halt().'` |
| rebar3 | 3 | `rebar3 --version` |

O CI usa Gleam 1.20.0 e Erlang/OTP 28.

## Dê vida a ela

```bash
git clone https://github.com/gabrielmaialva33/viva.git
cd viva
gleam deps download
gleam run
```

Nascem duas almas, cada uma no próprio processo OTP. Elas vivem 20 ticks, que são dois segundos simulados, e o programa termina.

## Faça ela sentir alguma coisa

Salve isto em `src/first_life.gleam`:

```gleam
import gleam/int
import gleam/io
import gleam/list
import viva/soul/soul
import viva_emotion/stimulus

pub fn main() {
  let assert Ok(her) = soul.start(1)
  io.println("born:           " <> soul.get_emotion(her))

  soul.feel(her, stimulus.Rejection, 0.9)
  io.println("after a blow:   " <> soul.get_emotion(her))

  // Dez minutos simulados, um décimo de segundo por vez.
  list.each(list.repeat(Nil, 6000), fn(_) { soul.tick(her, 0.1) })
  io.println("ten min later:  " <> soul.get_emotion(her))
  io.println("she remembers:  " <> int.to_string(list.length(soul.recall(her, 10))))
}
```

```bash
gleam run -m first_life
```

```
born:           neutral
after a blow:   sadness
ten min later:  serenity
she remembers:  1
```

O golpe empurra o humor dela na hora. Depois disso não acontece mais nada com ela: o humor volta sozinho para o ponto de repouso, e o momento forte fica como lembrança.

Troque `Rejection` por `Companionship`, `NearDeath` ou outro [estímulo](https://hexdocs.pm/viva_emotion/viva_emotion/stimulus.html), ou dê menos tempo para ela se recuperar.

## Rode os testes

```bash
gleam test
```

Os testes que precisam de uma biblioteca de GPU ou de um modelo se pulam e avisam.

## Quando algo falha

| O que aparece | O que fazer |
|:--|:--|
| `The program 'rebar3' was not found` | Instale o `rebar3`. Uma dependência em Erlang é compilada com ele. |
| `make build` falha num computador sem placa NVIDIA | Use `gleam build`. O `make build` também compila a biblioteca CUDA. |
| A porta 8080 está ocupada | Talvez outra VIVA ainda esteja rodando. Encerre-a: é nessa porta que ela publica o próprio estado. |

## Depois disso

- [Os experimentos e o que eles mostraram](../experiments/README.md)
- [As equações por trás do humor dela](mathematics.md)
- [Como contribuir](../../../../.github/CONTRIBUTING.md)
