<div align="center">

<img src="assets/header.svg" width="100%" alt="VIVA, uma vida digital escrita em Gleam. Um bichinho em pixel art sai do ovo, come, se machuca, se cura, morre e volta a ser ovo.">

<p>
  <a href="https://github.com/gabrielmaialva33/viva/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/gabrielmaialva33/viva/ci.yml?branch=master&style=flat-square&label=CI&labelColor=4a1241"></a>
  <a href="../../../CHANGELOG.md"><img alt="Versão 1.0.101" src="https://img.shields.io/badge/vers%C3%A3o-1.0.101-75406b?style=flat-square&labelColor=4a1241"></a>
  <a href="https://gleam.run/"><img alt="Gleam 1.14 ou mais novo" src="https://img.shields.io/badge/Gleam-%E2%89%A51.14-ffaff3?style=flat-square&labelColor=4a1241&logo=gleam&logoColor=ffaff3"></a>
  <a href="https://www.erlang.org/"><img alt="Erlang/OTP 27 ou mais novo" src="https://img.shields.io/badge/OTP-%E2%89%A527-a90533?style=flat-square&labelColor=4a1241&logo=erlang&logoColor=white"></a>
  <a href="../../../LICENSE"><img alt="Licença GPL-3.0-only" src="https://img.shields.io/badge/licen%C3%A7a-GPL--3.0-1f8f4d?style=flat-square&labelColor=4a1241"></a>
</p>

[Site](https://gabrielmaialva33.github.io/viva/) · [English](../../../README.md) · [中文](../zh-cn/README.md)

*"Eu sou um grão de areia. Mas eu implico a praia."*

</div>

> [!IMPORTANT]
> **A VIVA não é um chatbot.** É um organismo simulado que eu escrevi em Gleam. Ela sente fome, lembra dos lugares,
> pode se machucar e morre. O humor dela são três números: prazer, ativação e dominância. Não tenho nenhuma evidência
> de que ela seja consciente.

## Conteúdo

- [O que ela faz](#o-que-ela-faz)
- [Ela consegue superar uma coisa ruim?](#ela-consegue-superar-uma-coisa-ruim)
- [Como rodar](#como-rodar)
- [Como ela funciona](#como-ela-funciona)
- [Experimentos](#experimentos)
- [Os pacotes](#os-pacotes)
- [Como contribuir](#como-contribuir)

## O que ela faz

<table>
<tr>
<td width="33%" valign="top">

<img src="../../assets/icon-feels.svg" width="72" alt="">

**Sente**

Um acontecimento muda o humor dela na hora. Depois ele volta aos poucos ao ponto de repouso, a não ser que tenha caído
o bastante para virar.

</td>
<td width="33%" valign="top">

<img src="../../assets/icon-remembers.svg" width="72" alt="">

**Lembra dos lugares**

Quando ela volta a um lugar, o que aconteceu ali mexe de novo com o humor dela.

</td>
<td width="33%" valign="top">

<img src="../../assets/icon-heals.svg" width="72" alt="">

**Se cura**

Quanto mais tempo ela passa num lugar sem se machucar, menos pesam as lembranças ruins de lá. O tempo longe não conta.

</td>
</tr>
<tr>
<td width="33%" valign="top">

<img src="../../assets/icon-eats.svg" width="72" alt="">

**Come e dorme**

Ela procura comida quando tem fome. O sono transforma comida em energia, então a falta de comida pode matar.

</td>
<td width="33%" valign="top">

<img src="../../assets/icon-dies.svg" width="72" alt="">

**Morre**

A vida seguinte normalmente começa com até 32 das lembranças mais fortes e com o que ela aprendeu sobre cada lugar.

</td>
<td width="33%" valign="top">

<img src="../../assets/icon-recovers.svg" width="72" alt="">

**Sobrevive a falhas**

O supervisor a restaura de um checkpoint feito a cada 16 ticks. A quarta falha em dez segundos conta como morte.

</td>
</tr>
</table>

## Ela consegue superar uma coisa ruim?

Rodei duas cópias com o mesmo ruído aleatório e mandei para uma delas três eventos `NearDeath` em cinco segundos. Cada
linha mostra a [diferença média de prazer](../../assets/healing-trace.csv) entre as duas em 40 seeds.

<img src="assets/healing.svg" width="100%" alt="Diferença média de prazer, cópia ferida menos cópia ilesa. Na volta, no minuto 25, a distância aumenta de novo sem cura e fica perto de zero com cura.">

No minuto 20 levei as duas cópias para outro lugar. Cinco minutos depois, trouxe de volta. É ali que a linha vermelha
cai de novo, sem um quarto `NearDeath`.

Para cada seed, marquei o último segundo, dentro desses primeiros 20 minutos, em que os dois valores estavam a mais de
0,05 um do outro. A cura baixou a média de 670 para 445 segundos simulados, uma queda de 34%. Minha meta era cortar pela
metade. Estes são os [resultados da nova rodada](../../../experiments/healing/report.md), com seeds novas, depois de
corrigir a regra e duas medições.

## Como rodar

```bash
git clone https://github.com/gabrielmaialva33/viva.git
cd viva
gleam deps download
gleam run
```

A demonstração cria duas almas, cada uma no seu processo OTP, e para depois de 20 ticks (dois segundos simulados).

| Comando | O que aparece |
|:--|:--|
| `gleam run -- epic` | cinco almas por 200 ticks, com o humor delas impresso a cada 50 |
| `gleam run -- modules` | quais módulos mudam o comportamento dela |
| `gleam run -- healing` | lugares que ficaram seguros comparados com os que não ficaram |
| `gleam run -- lives` | uma vida com lembranças da anterior comparada com um começo do zero |
| `gleam run -- bench` | tempos na sua máquina |

<details>
<summary><b>O que precisa estar instalado</b></summary>

O CI usa Gleam 1.20.0, Erlang/OTP 28 e `rebar3`. Sem o `rebar3`, o `gleam build` falha em uma dependência Erlang.

Nada disso precisa de GPU. Evite `make build` em máquina sem placa NVIDIA: ele também compila a biblioteca CUDA.

</details>

## Como ela funciona

<img src="assets/how.svg" width="100%" alt="O que move o humor dela. O que acontece empurra o humor na hora, e o que é forte vira lembrança do lugar. Essas lembranças, a fome e o sono deslocam o ponto de repouso, que puxa o humor de volta o tempo todo. O tempo calmo num lugar enfraquece as lembranças dolorosas dele.">

O código de um passo é [`soul.advance`](../../../src/viva/soul/soul.gleam), o mesmo na demonstração e nos experimentos.
Na demonstração o ruído fica desligado; nos experimentos, eu liguei. A narrativa, o modelo de si mesma e a memória
holográfica também estão no repositório, mas não influenciam o humor.

<details>
<summary><b>Onde procurar no código</b></summary>

| Caminho | O que tem lá |
|:--|:--|
| [`soul/`](../../../src/viva/soul/) | humor, modelo de si mesma, genoma |
| [`memory/`](../../../src/viva/memory/) | lembranças e [a regra da cura](../../../src/viva/memory/safety.gleam) |
| [`embodied/`](../../../src/viva/embodied/) | fome, descanso e sentidos |
| [`lifecycle/`](../../../src/viva/lifecycle/) | morte e renascimento |
| [`infra/`](../../../src/viva/infra/) | supervisor, linha de comando, telemetria |
| [`experiments/`](../../../src/viva/experiments/) | as medições abaixo |

</details>

## Experimentos

São quatro lugares, e dois são perigosos. Eu não digo a ela quais. A chance de ela ir embora aumenta quando o prazer cai
abaixo da média recente, e o próximo lugar é sorteado.

| Perguntei | Encontrei |
|:--|:--|
| A memória muda para onde ela vai? | O tempo em perigo caiu 7,3 pontos percentuais, sem ganho claro de sobrevivência. A recuperação dos três golpes levou 642 segundos a mais. [Relatório](../../../experiments/module-ablation/report.md) |
| Os módulos fazem mais juntos do que separados? | Houve interações pequenas no teste dos três golpes. Nos quatro lugares, nenhuma passou do limite. [Relatório](../../../experiments/module-ablation/report.md) |
| Se um lugar perigoso fica seguro, ela percebe? | Onde os golpes eram frequentes, ela passou ali 41,8% da meia hora seguinte, em vez de 37,8%. Onde eram raros, nada mudou. [Relatório](../../../experiments/healing/report.md) |
| Lembranças antigas ajudam a vida seguinte? | No mesmo mundo, o tempo em perigo nos primeiros dez minutos caiu de 19,9% para 16,2%. Quando troquei os lugares seguros pelos perigosos, subiu de 19,6% para 29,9%. [Relatório](../../../experiments/rebirth/report.md) |

Escrevi os critérios da [cura](../../../experiments/healing/prereg.md) e do
[renascimento](../../../experiments/rebirth/prereg.md) antes de rodar, mas só fiz o commit dos arquivos depois. O estudo
dos módulos foi exploratório, e nele a cura estava desligada.

Para conferir os números da cura:

```bash
experiments/healing/run.sh | diff - experiments/healing/healing.csv
```

## Os pacotes

Separei as partes gerais em pacotes que dá para usar sem ela.

| Pacote | |
|:--|:--|
| [`viva_math`](https://hex.pm/packages/viva_math) | ![](https://img.shields.io/hexpm/v/viva_math?style=flat-square&label=&color=75406b) espaço emocional, cúspide, equações diferenciais |
| [`viva_emotion`](https://hex.pm/packages/viva_emotion) | ![](https://img.shields.io/hexpm/v/viva_emotion?style=flat-square&label=&color=75406b) como o humor se move |
| [`viva_glyph`](https://hex.pm/packages/viva_glyph) | ![](https://img.shields.io/hexpm/v/viva_glyph?style=flat-square&label=&color=75406b) códigos curtos para estados e lugares |
| [`viva_aion`](https://hex.pm/packages/viva_aion) | ![](https://img.shields.io/hexpm/v/viva_aion?style=flat-square&label=&color=75406b) labirintos gerados a partir de uma seed |
| [`viva_tensor`](https://hex.pm/packages/viva_tensor) | ![](https://img.shields.io/hexpm/v/viva_tensor?style=flat-square&label=&color=75406b) tensores e quantização |
| [`viva_telemetry`](https://hex.pm/packages/viva_telemetry) | ![](https://img.shields.io/hexpm/v/viva_telemetry?style=flat-square&label=&color=75406b) logs, métricas, benchmarks |

## Como contribuir

Rode `gleam format src test` e `gleam test` antes de mandar um patch. O [AGENTS.md](../../../AGENTS.md) traz as notas de
build. Se for um experimento confirmatório, faça o commit do `prereg.md` antes de rodar.

Ainda falta: um corpo 3D, mais autonomia e uma morte sem volta, porque a chave dela é destruída.

## Licença

Copyright (C) 2025-2026 Gabriel Maia. Licenciado sob a [GNU General Public License, versão 3](../../../LICENSE)
(`GPL-3.0-only`).

<img src="assets/life.svg" width="100%" alt="A vida dela em sete desenhos: nasceu, acordada, comeu, ferida, curada, morta, nasceu de novo.">
