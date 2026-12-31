# Status do projeto

O que existe na VIVA hoje, conferido com o código em 2026-12-31 (versão 1.0.101).

| Rótulo | Significado |
|:--|:--|
| **Implementado** | Roda com `gleam run` ou um dos comandos dele, e tem testes |
| **Experimental** | O código existe, mas nenhuma alma o usa. Quem chama é você |
| **Planejado** | Sem código |

"Implementado" quer dizer que o código roda, não que uma afirmação científica foi provada. Os resultados estão nos [experimentos](../experiments/README.md).

## Implementado

| Parte | Onde | Observação |
|:--|:--|:--|
| Humor: PAD, Ornstein-Uhlenbeck, cúspide | `viva/soul/soul`, `viva_emotion` | O ruído vem desligado por padrão |
| Corpo simulado | `viva/embodied/embodiment` | Come e dorme sozinha |
| Memória que muda o humor | `viva/memory/memory` | Até 512 memórias |
| Cura | `viva/memory/safety` | [Medida](../experiments/healing/report.md) |
| Renascimento com herança | `viva/lifecycle`, `soul.heir` | [Medido](../experiments/rebirth/report.md). O passado de outra alma [é equivalente](../experiments/inheritance/report.md) ao dela, dentro de meio ponto do tempo hostil inicial, entre almas de mesma natureza |
| Ressonância entre almas | `viva/soul/resonance` | Nenhum efeito no comportamento foi [encontrado](../experiments/module-ablation/report.md) com a regra em uso. Existe uma regra graduada, mas só o experimento `resonance` a usa, e os dados dele são exploratórios |
| Narrativa, imprinting, modelo de si mesma, vida interior | `viva/memory`, `viva/soul` | Ficam registrados, mas não mudam o humor dela |
| Interocepção | `viva/soul/interoception` | Só no Linux |
| Supervisão e recuperação | `viva/infra/supervisor` | Retoma a mesma vida depois de uma falha |
| Telemetria | `viva/infra/telemetry` | HTTP e JSON na porta 8080 |
| Almas no navegador | `site/live`, `site/kernel` | O mesmo passo em JavaScript e WebAssembly |

## Experimental

| Parte | Onde | O que falta |
|:--|:--|:--|
| Redes neurais, no backend Pure/CPU | `viva/neural` | Testadas, mas nenhuma alma pensa com elas |
| Aceleração Nx/EXLA | `viva/neural/nx_backend` | [Um provedor](backends.md#fornecer-o-nx). Nenhum vem incluído nem testado |
| Neuroevolução: NEAT, HoloNEAT, HoloMAP, CMA-ES | `viva/neural` | Veja o [VIVA-QD](../research/viva-qd/README.md) |
| Bibliotecas em Rust: burn, glands, jolt, llm | `native/` | [Compilar por conta própria](backends.md#outro-código-nativo) |
| Destilação de modelos de linguagem | `viva/neural/distillation` | A memória dela não recebe o resultado |
| Visão, leitura e raciocínio | `viva/embodied/senses` | Precisam de serviços locais. A audição não tem serviço |
| Genoma emocional | `viva/soul/genome` | Não é usado no nascimento |
| Broker de eventos do pensamento | `viva/infra/cognition/broker` | Nada publica nele |
| Corpo em Arduino | `viva/infra/hardware`, `viva/infra/serial` | O firmware não está mais no repositório |
| Redes líquidas e raciocínio em grafos | `services/cortex`, `services/ultra` | Programas em Python que o Gleam não chama |

O `viva_aion`, o pacote dos labirintos, é uma dependência que nenhum módulo importa ainda.

## Planejado

| Parte | Observação |
|:--|:--|
| Mortalidade criptográfica | Destruir uma chave tornaria a morte permanente |
| Avatar | O plano de 2025 era um corpo 3D em Bevy. Hoje só existe a criatura em pixels do site |
| Objetivos autônomos | Fase 8 do plano de 2025 |
| Medir a informação integrada (Φ) | A fórmula está na [matemática](../methods/mathematics.md); nenhum código a calcula |

## A primeira versão

A VIVA era um projeto em Elixir até a reescrita em Gleam. O [relatório técnico das fases 1 a 8](elixir/status.md), de janeiro de 2025, a descreve: a teoria, os limiares, o código da época e o plano original. As marcas de concluído dele se referem àquela versão.
