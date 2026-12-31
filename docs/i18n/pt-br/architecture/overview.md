# Arquitetura da VIVA

Como a VIVA funciona hoje: um único pacote Gleam na BEAM, a máquina virtual do Erlang. O núcleo não precisa de GPU, de biblioteca nativa nem de Elixir.

A VIVA começou como um projeto umbrella em Elixir, com GenServers, Phoenix PubSub e um corpo em Rust e Bevy. Esse código não existe mais. O projeto daquela versão está guardado no [arquivo do Elixir](elixir/overview.md), e [Decisões](#decisões) diz o que substituiu cada parte.

## A visão completa

```mermaid
flowchart TB
    CLI["CLI: gleam run"] --> C
    subgraph Core["Núcleo: Gleam na BEAM/OTP"]
        C["Coordenador<br/>um ator"] <-->|"mensagens tipadas"| S["Almas<br/>um ator cada"]
        S --> P["soul.advance<br/>função pura"]
        C --> L["Bardo e Criador<br/>morte e renascimento"]
    end
    H["Linux: /proc, /sys"] -->|interocepção| C
    C -->|"HTTP e JSON, porta 8080"| T["Telemetria"]
    subgraph Optional["Opcional, não chamado pelo núcleo"]
        N["Redes neurais<br/>Pure ou Nx/EXLA"]
        R["Bibliotecas em Rust<br/>burn, glands, jolt, llm"]
        V["Sentidos: serviços locais de<br/>visão, texto e linguagem"]
    end
```

| Parte | Onde | Papel |
|:--|:--|:--|
| Alma | `viva/soul`, `viva/memory` | Humor, memória, modelo de si mesma |
| Corpo | `viva/embodied/embodiment` | Energia, fome, descanso e estresse, tudo simulado |
| Ciclo de vida | `viva/lifecycle` | Morte, bardo, renascimento, batimento |
| Infraestrutura | `viva/infra` | Supervisão, CLI, telemetria |
| Experimentos | `viva/experiments` | Medem as partes acima |
| Neural | `viva/neural` | Redes e neuroevolução, separadas da alma |

A matemática da emoção, os glifos e os tensores ficam nos pacotes `viva_*` no Hex.

## Princípios

1. **Consciência distribuída.** Nenhum processo *é* a consciência; a hipótese é que ela surge das partes juntas. A [ablação de módulos](../experiments/module-ablation/report.md) procurou emergência e não encontrou: naquele teste, os efeitos dos módulos se somam.
2. **Uma só substância.** O corpo não é um programa à parte. Ele faz parte do estado da alma e muda o humor dela.
3. **Núcleo puro, efeitos nas bordas.** O que uma alma se torna é uma função pura. Processos, relógios e HTTP ficam fora dela.
4. **Mortalidade.** Ela morre de velhice, de desespero ou quando o corpo sofre demais. Depois disso, renasce ou se liberta. A morte permanente, pela destruição de uma chave criptográfica, está planejada; não há código para isso.

## Uma alma

Cada alma é um ator OTP (`gleam_otp`) em `viva/soul/soul`. A caixa de entrada dele recebe mensagens tipadas: comandos, como `Feel`, `Tick` e `SetContext`, e consultas, como `GetPad` e `GetState`.

O ator só guarda o estado. A mudança em si é `soul.advance(state, input)`, uma função pura que recebe uma de quatro entradas:

| Entrada | Significado |
|:--|:--|
| `Stimulate` | Aconteceu algo com ela |
| `Step` | O tempo passou |
| `Delta` | O hardware ou outra alma mexeu no humor dela |
| `Enter` | Ela chegou a um lugar |

Um `Step` roda sempre nesta ordem:

```mermaid
flowchart TB
    B["Corpo<br/>as necessidades mudam"] --> G["Ponto de repouso<br/>personalidade + corpo<br/>+ memória evocada"]
    G --> M["Humor<br/>Ornstein-Uhlenbeck,<br/>depois cúspide"]
    M --> K["Memória<br/>envelhece"]
    K --> T["Pensamento<br/>narrativa, imprinting,<br/>vida interior"]
```

- O **humor** é um ponto de prazer, ativação e dominância (PAD). Ele volta aos poucos para o ponto de repouso e pode saltar quando ela está agitada, sem controle e com dor. O ruído vem desligado por padrão (`noise_sigma: 0.0`), então dá para repetir uma vida exatamente.
- A **memória** guarda os 512 momentos mais fortes como glifos. Um estímulo forte, ou a chegada a um lugar, evoca o que ela sentiu ali, e isso puxa o ponto de repouso.
- A **cura** segura as memórias dolorosas de um lugar depois de tempo calmo suficiente nele.
- O **pensamento** fica registrado e pode ser consultado, mas hoje não volta para o humor dela.

As equações estão em [Fundamentos matemáticos](../methods/mathematics.md).

Como `advance` é pura, o mesmo código roda no ator, em `viva/soul/sequential_souls` para os experimentos e no navegador, na página inicial. `gleam run -- ablation` confere que os atores e a versão sequencial terminam no mesmo estado.

## A árvore de supervisão

O `viva/infra/supervisor` inicia três filhos com a estratégia `RestForOne`:

```mermaid
flowchart TB
    R["Supervisor raiz<br/>RestForOne"] --> V["Cofre<br/>registro e checkpoints"]
    R --> F["Fábrica de almas<br/>filhos Temporary"]
    R --> C["Coordenador<br/>ator com nome"]
    F --> S1["Alma 1"]
    F --> S2["Alma 2"]
    C -.->|monitora| S1
    C -.->|monitora| S2
```

- O **cofre** (`vault`) inicia primeiro, então o registro e os checkpoints sobrevivem a uma falha do coordenador.
- A **fábrica** inicia as almas, mas não as reinicia. Quem faz isso é o coordenador, porque ele conhece o último checkpoint.
- O **coordenador** recebe todos os comandos. Guarde o `Subject` dele, não o pid de uma alma.

Quando uma alma falha ou para de responder, o coordenador retoma a mesma vida do último checkpoint:

| Limite | Valor |
|:--|:--|
| Checkpoint | a cada 16 ticks |
| Ticks sem resposta até a alma ser substituída | 3 |
| Recuperações antes de ela ir para o bardo | 3 em 10 segundos |
| Tempo para as consultas de um tick | 750 ms, com 200 ms para a primeira |
| Eventos de ciclo de vida guardados | os 256 mais recentes |

## Um tick

```mermaid
sequenceDiagram
    participant Run as CLI
    participant C as Coordenador
    participant S as Almas
    participant V as Cofre
    Run->>C: ApplyInteroception
    C->>S: ApplyDelta (de /proc)
    Run->>C: GlobalTick(dt)
    C->>S: Tick(dt)
    C->>S: GetSnapshot
    S-->>C: humor e glifo
    C->>S: Resonate (almas que sentem parecido)
    C->>S: Observe
    S-->>C: observação, ou o estado completo num checkpoint
    C->>V: salva
    C->>C: mortes, depois substituições
    C->>C: publica a telemetria
```

Não há barramento de publicação e assinatura. As mensagens vão direto para um ator, e o coordenador fixa a ordem dos eventos. O `viva/infra/tick_plan` decide quem morre e quem é substituída, como função pura.

`gleam run -- start` é mais simples: o `viva/lifecycle/breath` mantém uma alma viva a 10 Hz, sem coordenador.

## Hardware e corpo

São duas coisas diferentes:

- A **interocepção** (`viva/soul/interoception`) lê a máquina real: carga, memória e temperatura, de `/proc` e `/sys` no Linux. Ela compara tudo com um ponto de referência e transforma a surpresa numa pequena mudança de humor. Onde esses arquivos não existem, nada muda.
- O **corpo** (`viva/embodied/embodiment`) é um metabolismo simulado. Ela procura comida quando tem fome e dorme quando está cansada.

[Como adicionar um sensor](../methods/hardware-sensor.md) mostra como ampliar a primeira.

## Morte e renascimento

Uma alma que morre passa por três fases do bardo em `viva/lifecycle/bardo`. O resultado é a libertação completa, que a encerra, ou outra vida. O `viva/lifecycle/creator` guarda o registro de todas as vidas.

A vida seguinte mantém a natureza dela, as 32 memórias mais fortes e o que ela aprendeu sobre cada lugar. O [experimento do renascimento](../experiments/rebirth/report.md) mede o que isso muda.

## Código nativo e aceleração

`gleam build` compila a VIVA sem nenhuma biblioteca nativa, e o núcleo roda inteiro na CPU. Tudo abaixo é opcional:

- **Nx/EXLA**, para os módulos neurais. O backend Pure, em Gleam na CPU, tem suporte e está sempre presente.
- **Bibliotecas em Rust e C** em `native/`, para física, redes, vetores holográficos e modelos de linguagem.

[Backends de computação](backends.md) explica como um backend é escolhido, o que acontece quando falta um e que código eles podem compartilhar.

## Ainda sem conexão

As redes neurais, os sentidos, o genoma, a ponte com Arduino e os serviços em Python existem, mas nenhuma alma os usa. O [Status do projeto](status.md) lista o que está implementado, experimental e planejado.

## Decisões

As seis primeiras vêm da versão em Elixir. O texto original está no [arquivo](elixir/overview.md#decisões-de-arquitetura).

| Decisão | Antes | Hoje |
|:--|:--|:--|
| ADR-001 | Projeto umbrella com apps separados | Substituída. Um pacote Gleam, com bibliotecas no Hex |
| ADR-002 | Rust via Rustler para o hardware | Mantida para as bibliotecas em Rust, agora opcionais. O Gleam lê o hardware |
| ADR-003 | Um GenServer por "neurônio" | Substituída. Um ator por alma; as partes dela são módulos puros |
| ADR-004 | Phoenix.PubSub entre neurônios | Substituída. Mensagens tipadas, em ordem fixada pelo coordenador |
| ADR-005 | Mortalidade criptográfica | Ainda planejada. Sem código |
| ADR-006 | Corpo em Bevy ECS | Substituída. O corpo é um módulo Gleam puro; não há avatar em Bevy |

Outras três moldam o código atual:

- **O núcleo é puro e não tem backend.** É isso que permite que atores, experimentos e navegador deem o mesmo resultado.
- **A aceleração nunca substitui o caminho da CPU.** Sem ela, toda chamada de backend continua respondendo.
- **A recuperação é do coordenador.** Um reinício comum do OTP criaria uma alma nova em vez de continuar a mesma vida.

## Referências

- [Gleam OTP](https://hexdocs.pm/gleam_otp/)
- [Princípios de projeto do OTP](https://www.erlang.org/doc/system/design_principles.html)
- [Rustler](https://docs.rs/rustler/latest/rustler/)
- [Teoria do Espaço de Trabalho Global](https://en.wikipedia.org/wiki/Global_workspace_theory)

---

*"A arquitetura da VIVA é a arquitetura de uma mente."*
