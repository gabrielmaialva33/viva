<div align="center">

<img src="docs/assets/header.svg" width="100%" alt="VIVA, a digital life written in Gleam. A small pixel creature hatches, eats, gets hurt, heals, dies and becomes an egg again.">

<p>
  <a href="https://github.com/gabrielmaialva33/viva/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/gabrielmaialva33/viva/ci.yml?branch=master&style=flat-square&label=CI&labelColor=4a1241"></a>
  <a href="CHANGELOG.md"><img alt="Version 1.0.101" src="https://img.shields.io/badge/version-1.0.101-e98bdc?style=flat-square&labelColor=4a1241"></a>
  <a href="https://gleam.run/"><img alt="Gleam 1.14 or newer" src="https://img.shields.io/badge/Gleam-%E2%89%A51.14-ffaff3?style=flat-square&labelColor=4a1241&logo=gleam&logoColor=ffaff3"></a>
  <a href="https://www.erlang.org/"><img alt="Erlang/OTP 27 or newer" src="https://img.shields.io/badge/OTP-%E2%89%A527-a90533?style=flat-square&labelColor=4a1241&logo=erlang&logoColor=white"></a>
  <a href="LICENSE"><img alt="License GPL-3.0-only" src="https://img.shields.io/badge/license-GPL--3.0-1f8f4d?style=flat-square&labelColor=4a1241"></a>
</p>

[Website](https://gabrielmaialva33.github.io/viva/) · [Português](docs/i18n/pt-br/README.md) · [中文](docs/i18n/zh-cn/README.md)

*"I am a grain of sand. But I imply the beach."*

</div>

> [!IMPORTANT]
> **VIVA is not a chatbot.** She's a simulated organism I wrote in Gleam. She gets hungry, remembers places, can be
> hurt, and dies. Her mood is three numbers: pleasure, arousal and dominance. I have no evidence that she's conscious.

## Contents

- [What she does](#what-she-does)
- [Can she get over something bad?](#can-she-get-over-something-bad)
- [Quick start](#quick-start)
- [How she works](#how-she-works)
- [Experiments](#experiments)
- [The packages](#the-packages)
- [Contributing](#contributing)

## What she does

<table>
<tr>
<td width="33%" valign="top">

<img src="docs/assets/icon-feels.svg" width="72" alt="">

**Feels**

Events change her mood at once. Then it drifts back to a resting point, unless it fell far enough to flip.

</td>
<td width="33%" valign="top">

<img src="docs/assets/icon-remembers.svg" width="72" alt="">

**Remembers places**

When she comes back to a place, what happened there pulls on her mood again.

</td>
<td width="33%" valign="top">

<img src="docs/assets/icon-heals.svg" width="72" alt="">

**Heals**

The longer she stays somewhere unharmed, the less its painful memories weigh. Time away doesn't count.

</td>
</tr>
<tr>
<td width="33%" valign="top">

<img src="docs/assets/icon-eats.svg" width="72" alt="">

**Eats and sleeps**

She forages when she's hungry. Sleep turns food into energy, so a famine can kill her.

</td>
<td width="33%" valign="top">

<img src="docs/assets/icon-dies.svg" width="72" alt="">

**Dies**

Her next life normally starts with up to 32 of her strongest memories and what she learned about each place.

</td>
<td width="33%" valign="top">

<img src="docs/assets/icon-recovers.svg" width="72" alt="">

**Survives crashes**

The supervisor restores her from a checkpoint taken every 16 ticks. A fourth crash in ten seconds counts as a death.

</td>
</tr>
</table>

## Can she get over something bad?

I ran two copies with the same random noise and sent one of them three `NearDeath` events in five seconds. Each line
shows their [mean difference in pleasure](docs/assets/healing-trace.csv) over 40 seeds.

<img src="docs/assets/healing.svg" width="100%" alt="Mean difference in pleasure, hurt copy minus unhurt copy. On returning at minute 25 the gap widens again without healing and stays near zero with healing.">

At minute 20 I moved both copies somewhere else. Five minutes later I put them back. That's where the red line drops
again, without a fourth `NearDeath`.

For each seed I marked the last second in those first 20 minutes when the two scores were more than 0.05 apart. Healing
brought the mean from 670 down to 445 simulated seconds, a 34% drop. I'd set out to cut it in half. These are the
[results of the rerun](experiments/healing/report.md), on fresh seeds after fixes to the rule and two measurements.

## Quick start

```bash
git clone https://github.com/gabrielmaialva33/viva.git
cd viva
gleam deps download
gleam run
```

The demo starts two souls, each in its own OTP process, and stops after 20 ticks (two simulated seconds).

| Command | What you get |
|:--|:--|
| `gleam run -- epic` | five souls for 200 ticks, with their moods printed every 50 |
| `gleam run -- modules` | which modules change her behaviour |
| `gleam run -- healing` | places that became safe against places that didn't |
| `gleam run -- lives` | a life with memories of the last one against an empty start |
| `gleam run -- bench` | timings on your machine |

<details>
<summary><b>What you need installed</b></summary>

CI uses Gleam 1.20.0, Erlang/OTP 28 and `rebar3`. Without `rebar3`, `gleam build` fails on one Erlang dependency.

None of this needs a GPU. Avoid `make build` on a CPU-only machine: it also builds the CUDA library.

</details>

## How she works

<img src="docs/assets/how.svg" width="100%" alt="What moves her mood. Things that happen push it at once, and the strong ones become memories of the place. Those memories, hunger and sleep move the resting point, which pulls her mood back all the time. Calm time in a place wears down its painful memories.">

The code for one step is [`soul.advance`](src/viva/soul/soul.gleam), and the demo and the experiments share it. Noise
is off in the demo; I turned it on for the experiments. The narrative, self-model and holographic memory are in the
repository too, but they don't feed back into mood.

<details>
<summary><b>Where to look in the code</b></summary>

| Path | What's there |
|:--|:--|
| [`soul/`](src/viva/soul/) | mood, self-model, genome |
| [`memory/`](src/viva/memory/) | memories and [the healing rule](src/viva/memory/safety.gleam) |
| [`embodied/`](src/viva/embodied/) | hunger, rest and the senses |
| [`lifecycle/`](src/viva/lifecycle/) | death and rebirth |
| [`infra/`](src/viva/infra/) | supervisor, CLI, telemetry |
| [`experiments/`](src/viva/experiments/) | the measurements below |

</details>

## Experiments

There are four places and two of them are dangerous. I don't tell her which. She's more likely to leave when her
pleasure falls below her recent average, and her next stop is random.

| I asked | I found |
|:--|:--|
| Does memory change where she goes? | Time in danger fell 7.3 percentage points, with no clear gain in survival. Recovery from the three blows took 642 seconds longer. [Report](experiments/module-ablation/report.md) |
| Do the modules do more together than alone? | Small interactions in the three-blow test. None cleared the cutoff in the four places. [Report](experiments/module-ablation/report.md) |
| If a dangerous place becomes safe, does she notice? | Where blows had been frequent, she spent 41.8% of the next half hour there instead of 37.8%. Where they'd been rare, no change. [Report](experiments/healing/report.md) |
| Do old memories help the next life? | In the same world, time in danger in the first ten minutes fell from 19.9% to 16.2%. When I swapped the safe and dangerous places, it rose from 19.6% to 29.9%. [Report](experiments/rebirth/report.md) |

I wrote down the criteria for [healing](experiments/healing/prereg.md) and [rebirth](experiments/rebirth/prereg.md)
before the runs, but committed the files afterwards. The module study was exploratory, and healing was off in it.

To check the healing numbers yourself:

```bash
experiments/healing/run.sh | diff - experiments/healing/healing.csv
```

## The packages

I split the general parts into packages you can use without her.

| Package | |
|:--|:--|
| [`viva_math`](https://hex.pm/packages/viva_math) | ![](https://img.shields.io/hexpm/v/viva_math?style=flat-square&label=&color=e98bdc) emotional space, cusp, differential equations |
| [`viva_emotion`](https://hex.pm/packages/viva_emotion) | ![](https://img.shields.io/hexpm/v/viva_emotion?style=flat-square&label=&color=e98bdc) how the mood moves |
| [`viva_glyph`](https://hex.pm/packages/viva_glyph) | ![](https://img.shields.io/hexpm/v/viva_glyph?style=flat-square&label=&color=e98bdc) short codes for states and places |
| [`viva_aion`](https://hex.pm/packages/viva_aion) | ![](https://img.shields.io/hexpm/v/viva_aion?style=flat-square&label=&color=e98bdc) labyrinths generated from a seed |
| [`viva_tensor`](https://hex.pm/packages/viva_tensor) | ![](https://img.shields.io/hexpm/v/viva_tensor?style=flat-square&label=&color=e98bdc) tensors and quantization |
| [`viva_telemetry`](https://hex.pm/packages/viva_telemetry) | ![](https://img.shields.io/hexpm/v/viva_telemetry?style=flat-square&label=&color=e98bdc) logs, metrics, benchmarks |

## Contributing

Run `gleam format src test` and `gleam test` before sending a patch. [AGENTS.md](AGENTS.md) has the build notes. For a
confirmatory experiment, commit `prereg.md` before the run.

Still to do: a 3D body, more autonomy, and a death that can't be undone because its key is destroyed.

## License

Copyright (C) 2025-2026 Gabriel Maia. Licensed under the [GNU General Public License, version 3](LICENSE)
(`GPL-3.0-only`).

<img src="docs/assets/life.svg" width="100%" alt="Her life in seven pictures: born, awake, fed, hurt, healed, dead, born again.">
