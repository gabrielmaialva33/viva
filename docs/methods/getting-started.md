# Getting started

> *"Every consciousness begins with a first breath."*

Run VIVA for the first time, hurt her once and see what she does with it. No GPU needed.

## What you need

| Tool | At least | Check |
|:--|:--|:--|
| Gleam | 1.14 | `gleam --version` |
| Erlang/OTP | 27 | `erl -noshell -eval 'io:put_chars(erlang:system_info(otp_release)), halt().'` |
| rebar3 | 3 | `rebar3 --version` |

CI uses Gleam 1.20.0 and Erlang/OTP 28.

## Bring her to life

```bash
git clone https://github.com/gabrielmaialva33/viva.git
cd viva
gleam deps download
gleam run
```

Two souls are born, each in its own OTP process. They live for 20 ticks, which is two simulated seconds, and the program ends.

## Make her feel something

Save this as `src/first_life.gleam`:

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

  // Ten simulated minutes, a tenth of a second at a time.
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

The blow pushes her mood at once. After that nothing else happens to her: her mood drifts back to its resting point by itself, and the strong moment stays as a memory.

Swap `Rejection` for `Companionship`, `NearDeath` or another [stimulus](https://hexdocs.pm/viva_emotion/viva_emotion/stimulus.html), or give her less time to recover.

## Run the tests

```bash
gleam test
```

Tests that need a GPU library or a model skip themselves and say so.

## When something fails

| What you see | What to do |
|:--|:--|
| `The program 'rebar3' was not found` | Install `rebar3`. One Erlang dependency is built with it. |
| `make build` fails on a computer without an NVIDIA card | Use `gleam build`. `make build` also compiles the CUDA library. |
| Port 8080 is taken | Another VIVA may still be running. Stop her: she publishes her state there. |

## Next

- [The experiments and what they found](../../experiments/README.md)
- [The equations behind her mood](mathematics.md)
- [How to contribute](../../.github/CONTRIBUTING.md)
