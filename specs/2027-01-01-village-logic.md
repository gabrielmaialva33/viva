# Vilarejo: a lógica do jogo

Estado: segunda versão, aprovada em 2027-01-01. O plano está em `2027-01-01-village-logic-plan.md`. Cobre **só as regras e uma
versão jogável sem gráficos**. Mapa, arte e motor gráfico ficam para outro documento.

Este arquivo está fora de `docs/` de propósito: o site publica `docs/` inteiro e exige três idiomas.

## O que é

Um jogo de cuidado, no navegador. A partida dura 15 minutos no relógio do vilarejo, menos para quem pula as esperas. Doze
moradores passaram por uma tempestade: oito já estão no vilarejo, e quatro ainda vão chegar pela estrada. Cada um tem a alma
completa da VIVA e medo do lugar onde apanhou. O jogador não mexe no que eles sentem: ele decide quem vai para o abrigo, e
quando. Não dá tempo de ajudar todos, e essa é a pergunta do jogo: **quem eu ajudo agora e quem vai ter que esperar?**

Dá certo se, jogando sem gráficos, uma pessoa nova entende sozinha por que escolheu alguém e quer jogar outra vez.

## Onde a VIVA vai além

Moradores com memória já existem em vários jogos. Nos que pesquisamos:

| Jogo | O que faz | O que fazemos de outro jeito |
|---|---|---|
| RimWorld | Cada lembrança ruim tem prazo para sumir | O medo não some com o tempo. Só passa vivendo calma no lugar que machucou |
| Darkest Dungeon | O estresse baixa em vagas limitadas na cidade | Também temos vagas, mas o tempo de cada cura sai da vida de cada um |
| Dwarf Fortress | Guarda as lembranças mais fortes, que voltam e mudam a personalidade | A nossa fica ligada ao lugar, e a calma vivida ali a segura |
| Massive Chalice | Heróis envelhecem, e os filhos herdam traços | O herdeiro recebe a desconfiança do lugar **e** o quanto ela já tinha sarado |
| Hearth & Heirs, MarkedKin (os dois em alfa) | Vilarejos que lembram, com gerações | O jogador pode ver como seria o vilarejo sem ele |

Três coisas são o coração do jogo e não podem ser cortadas:

1. **Só a calma cura.** Não existe item, botão nem espera que tire o medo.
2. **O cuidado atravessa gerações.** Quem morre antes de sarar deixa ao herdeiro exatamente a calma que faltava. O que passa é a
   desconfiança do lugar e o progresso, não a dor: num teste com 48 almas, a confiança passou igual em todas, mas os herdeiros
   de quem viveu muito depois da tempestade já não sentiam a lembrança ruim. Neste documento, "medo" é essa desconfiança.
3. **O vilarejo sem você.** No fim, o jogo mostra o mesmo vilarejo, com a mesma sorte, sem nenhuma ajuda.

Não achamos nenhum jogo que faça o 2 ou o 3 desse jeito, mas a busca foi curta. Isso não é prova de que não exista.

## As regras

Os tempos são os do nosso relógio. 1 segundo nosso são 5 segundos deles.

**Começo**
- 12 moradores. Metade tem medo dos espinhos, metade das amoreiras.
- 8 estão no vilarejo desde o começo. Os outros 4 chegam pela estrada, um por vez, entre o minuto 2 e o minuto 8 e 20 s. O
  jogador sabe que vêm quatro, mas não quando nem com que medo.
- Antes da partida, cada um viveu um tempo de paz no lugar (até 2 min 20 s), com comida, e depois levou de 2 a 5
  golpes. Todo medo pede de 1 a 10 minutos de calma. Quem sai fora disso, ou morre no passado, é sorteado de novo, sempre do
  mesmo jeito para a mesma semente.
- 4 são herdeiros: quem apanhou foi a geração anterior.
- Os doze papéis são sempre os mesmos, mas cada vilarejo os distribui de outro jeito. Assim, nem quem joga de novo sabe quem vem.
- 4 são idosos e morrem entre o minuto 5 e o 11. Quem é idoso e vem pela estrada vive pelo menos 3 minutos depois de chegar. A
  hora aparece desde que a pessoa está no vilarejo. É um prazo do jogo, separado da idade que a alma conta (`look().age`).

**Cura**
- Falta, em segundos deles: `ln(19000) × (tempo vivido no lugar até o último golpe + 60) ÷ golpes − calma vivida depois dele`,
  arredondado para cima. É a regra da alma (`safety.trust`) ao contrário, e `calmNeeded`, em `notebook.js`, já faz essa conta.
- Está em paz quem chega a 0,95 de confiança no lugar onde apanhou.
- Só conta a calma vivida no lugar do medo. Sair não apaga o que já foi vivido.

**Abrigo**
- São 3, com 1 vaga cada. Um abrigo vazio vai para onde for preciso.
- O jogador manda alguém para um abrigo vazio. A vaga fica reservada na hora da ordem.
- Quem sara volta para casa sozinho, e a vaga abre quando ele sai.
- Não é uma prisão: se uma necessidade fica abaixo de 0,30 e o estresse chega a 0,05, ele também volta.
- O jogador pode mandar alguém voltar antes de sarar, para dar a vaga a outro. O que já foi vivido continua valendo.

**Caminho e chuva**
- Ir leva 5 s, e voltar também. A alma só muda de lugar quando o corpo chega, então os segundos da
  volta ainda contam como calma. Quem está no caminho não recebe ordens.
- **Ninguém anda na chuva, sem exceção.** Só sai quem consegue chegar antes de a chuva começar naquele lugar. Quem já está no
  abrigo espera lá, e a vaga continua ocupada.
- Espinhos e amoreiras têm chuvas separadas, que podem coincidir. Cada uma dura de 30 a 50 s. A primeira começa entre 30 s e 2
  min 20 s, e as folgas vão de 50 s a 2 min 20 s. Todas terminam até o minuto 12.
- A previsão dos dois lugares aparece inteira desde o começo.
- Por isso ninguém apanha durante a partida. A chuva só fecha o caminho, e nenhum medo aumenta.

**Comida**
- Ninguém precisa alimentar ninguém. A macieira e as amoreiras têm comida. Nos espinhos não há, mas quem vai para lá leva uma
  cesta e come sozinho quando a saciedade fica abaixo de 0,45. A cesta não acaba, então não tem contador.

**Casa**
- Quem está livre fica na macieira, em segurança, e cuida da própria fome. Ali o medo não diminui.

**Morte**
- Quando um idoso morre, nasce na hora um herdeiro, na macieira, com a mesma contagem. A vaga dele abre.
- Se alguém morrer de fome ou desespero, não tem herdeiro na partida. Nas simulações isso não aconteceu.

**Fim**
- Aos 15 minutos. São sempre 16 vidas: os 12 moradores e os 4 herdeiros que nascem na partida. O resultado é quantas terminaram
  em paz. Vida que não chegou a nascer conta como sem paz. Não existe tela de derrota.
- Cada morador conta o que lembra do seu cuidado: quem foi para o abrigo, quem esperou e não foi chamado, quem recebeu do mais
  velho uma cura pela metade. Só fatos da partida, sem nota nem julgamento. A ideia vem do jogo oficial Thronglets, em que no
  fim os bichos dizem quem você foi.
- Ao lado de cada um, **como seria sem você**: quanto medo teria sobrado e o que o herdeiro teria recebido. Não é um placar
  contra zero. Sem ordens, ninguém volta ao lugar que teme, e todo medo termina do tamanho que começou (conferido em 4
  vilarejos). Por isso não precisa simular uma segunda partida: o medo do começo já é a resposta.

**Relógio**
- Três botões: pausa, normal e **pular**. Dá para dar ordens em pausa, quantas quiser. Nada no jogo premia rapidez.
- Pular corre o tempo até o próximo acontecimento que pode pedir uma escolha: uma vaga abriu, alguém chegou, um idoso morreu, a
  chuva parou onde alguém espera e há abrigo vazio, alguém voltou para casa ainda com medo e já pode sair, ou a partida acabou. São umas 17 paradas por partida.

## O que a simulação mostrou

Partidas inteiras com as almas de verdade e um jogador automático: 16 por linha, com os mesmos 16 vilarejos em todas, que não
foram usados para escolher as regras. ± é o erro padrão.

| Jogador | Vidas em paz, de 16 | Diferença para a primeira linha |
|---|---|---|
| Olha a idade e o tamanho do medo | 11,8 ± 0,4 | — |
| O mesmo, dando ordens em pausa | 11,7 ± 0,4 | −0,1 ± 0,1 |
| O mesmo, mas age só a cada 8 s | 11,5 ± 0,4 | −0,3 ± 0,2 |
| Sempre o medo menor | 10,6 ± 0,5 | −1,2 ± 0,2 |
| Fila montada no começo; quem chega vai para o fim | 10,1 ± 0,4 | −1,7 ± 0,1 |
| Sem ordem | 8,6 ± 0,4 | −3,2 ± 0,4 |
| Sempre o medo maior | 6,3 ± 0,5 | −5,5 ± 0,3 |
| Ninguém ajuda | 0 | −11,8 ± 0,4 |

São umas 12 ordens por partida. Nas primeiras regras eram 170, e na versão anterior, 33. Ninguém morreu de fome nem apanhou.
Nenhuma partida salvou as 16: a melhor salvou 15. Pressa quase não conta, como queríamos.

**Quanto as escolhas pesam.** Medido depois, em 30 vilarejos novos (1001 a 1030), com o mesmo `village.js` e uma alma falsa que só
conta segundos:
- Em 6 de cada 11 escolhas, mandar outra pessoa muda o resultado, e a diferença média entre a melhor e a pior é de 0,65 vida.
- Olhar a idade e o medo salva 12,1. A melhor ordem que uma busca achou, sabendo de antemão quem chega, salva 13,1. Mandar na
  ordem da lista salva 9,7. Há o que aprender, mas uma regra simples já chega perto do teto.
- **A alma não muda o placar.** Nos 4 vilarejos conferidos, a alma falsa e a de verdade deram o mesmo número. O que cada um sente é
  real e diferente, mas hoje só existe para quem olha. Dar peso a isso seria uma regra nova.

**De onde vieram as mudanças desta versão.** Uma revisão independente achou dois problemas na anterior, e eu confirmei os dois:
- Uma fila montada no primeiro minuto empatava com quem olhava a situação o tempo todo. Com gente chegando pela estrada, não
  empata mais: nos três grupos de vilarejos que testamos, a fila perdeu por 0,7 a 1,7 vida.
- Compensava fazer alguém apanhar logo no começo, porque mais golpes em menos tempo encurtam a cura. Como ninguém anda na chuva,
  isso não é mais possível.

**O que testamos e deixamos de fora:**
- **Notícia:** quem sarou encoraja outro a ir sozinho no tempo seco. Salvava 1,4 vida a mais, mas a fila pronta voltava a
  empatar: o jogo se jogava sozinho. Fica guardada para testar com pessoas.
- **Maçã rara:** uma a cada 60 s fazia gente morrer de fome, e cuidar da cesta não trazia ganho que se repetisse.
- **Companhia:** quem sarou ficar ao lado de quem tem medo. Aumentava as ordens e não melhorava o resultado.

**O que cada um sente ainda não virou regra.** Testamos seis jeitos, com uma alma falsa que imita o ânimo (a média lenta do prazer,
`habit`). Cada um teve de 24 a 96 vilarejos. A pergunta era sempre a mesma: quem olha o sentimento joga melhor do que quem ignora?

| Regra testada | O que aconteceu |
|---|---|
| Só sai de casa quem tem ânimo | Menos escolhas que pesam: 4 por partida, e não 6 |
| Medo maior exige mais ânimo | O mesmo: 3 |
| Com pouco ânimo, aguenta pouco tempo no abrigo | De 15 a 30 ordens, e olhar o ânimo não ganha nada |
| Quem tem ânimo pode dividir o abrigo | Salva até 2 vidas a mais, mas do jeito óbvio. Escolher quem não importa, e errar custa menos |
| O fim conta também o ânimo | A ajuda custa ânimo, o que é verdade e bonito, mas a melhor ordem é a mesma |
| Quem lembra muito dos golpes faz visitas curtas e descansa | Quem conhece a pessoa perde para quem ignora: −0,5 ± 0,1 |

O ânimo sobe em casa e desce no abrigo no mesmo ritmo para todos: é um relógio, não uma pessoa. O que é de cada um é a lembrança
ruim (`dread`): em 144 almas de verdade, a primeira visita prevê a segunda (correlação de 0,98), e ela não depende do tamanho do
medo. Se um sentimento virar regra, o melhor candidato é esse, e de outro jeito que não o da última linha.

**O que a simulação não responde:**
- **Se é divertido.** O maior risco continua sendo o jogo ficar parado: o maior tempo sem ordens é de uns 200 segundos por
  partida. O botão de pular existe por isso.
- **Se a previsão serve para alguma coisa.** Escolher quem curar pelo tempo seco não mudou o resultado, nem com chuvas três
  vezes mais longas. Ela explica por que alguém não pode sair agora. Se as pessoas também não usarem, sai.
- **Se mandar voltar antes serve.** Trocar quem está no abrigo não mudou nada no teste. Fica para a pessoa poder corrigir uma
  escolha.

## Como o código se organiza

Em `site/assets/village/`, sem nada de tela, no padrão de `site/assets/game/`:

| Arquivo | Faz | Depende de |
|---|---|---|
| `rules.js` | Todos os números das regras | nada |
| `luck.js` | Um sorteio separado para cada assunto e cada morador, a partir da semente | nada |
| `sky.js` | A previsão de chuva | `rules.js`, `luck.js` |
| `cast.js` | Quem é quem: o lugar que cada um teme, quem é herdeiro e quem é idoso | `rules.js`, `luck.js` |
| `fear.js` | De que lugar alguém tem medo e quanta calma falta | a alma |
| `past.js` | O que cada um viveu antes da partida | a alma, `rules.js`, `luck.js`, `cast.js`, `fear.js` |
| `village.js` | A partida: um segundo por vez, ordens, estado e registro | todos acima |
| `ahead.js` | O que o abrigo daria a alguém, se nada mudar: quando o medo acaba, o que acaba antes e quando a vaga abre | `rules.js`, `sky.js` |
| `mood.js` | Como cada um se sente, numa palavra. Nenhuma regra usa | nada |
| `story.js` | Transforma o que aconteceu em fatos, sem frases prontas, e compara com "sem você" | `rules.js` |

`village.js` oferece:
- `begin(soul, seed)`: uma partida nova.
- `second()`: um segundo de todos. Responde a lista do que pode pedir uma escolha, ou uma lista vazia.
- `skip(limit)`: vários segundos, até um acontecimento ou até `limit`, para a página não travar. Responde a
  mesma lista, vazia se chegou ao limite.
- `order(name, ...)`: `shelter(morador, abrigo)` ou `leave(morador)`. Responde `{ ok }` ou `{ ok: false, why }`.
- `view`: o estado, congelado, com o que a tela precisa.
- `record()` e `replay(soul, record)`: versão das regras, semente e ordens bastam para viver tudo de
  novo. `replay` responde `null` se o registro é de outra versão.

**Estados de um morador**, um de cada vez:

| Estado | Ordem que aceita | Sai dele quando |
|---|---|---|
| `coming` (ainda na estrada, fora da tela) | nenhuma | chega: vai para `home` |
| `home` | `shelter` | recebe a ordem: vai para `going` |
| `going` | nenhuma | chega: vai para `inside` |
| `inside` | `leave` | sara, precisa sair ou recebe a ordem, e o caminho está seco: vai para `back` |
| `back` | nenhuma | chega: vai para `home` |
| `dead` | nenhuma | nunca |

Quando um idoso morre, em qualquer estado, o destino e a vaga dele são apagados, e a família volta para `home` com a vida
seguinte. Cada morador tem um número de família, que não muda, e um número de vida, que muda.

**Recusas de uma ordem** (`why`): `busy` (o morador não está no estado certo), `taken` (abrigo ocupado), `rain` (não dá para
chegar seco), `calm` (não tem medo para curar), `over` (a partida acabou).

**Ordem de cada segundo:**
1. Quem chega pela estrada.
2. Idosos que morrem. O herdeiro começa a viver no segundo seguinte.
3. Quem termina de caminhar.
4. Quem come da cesta.
5. Um segundo de cada alma, sempre na mesma ordem.
6. Quem sai do abrigo.
7. Os fatos para a história.

As ordens do jogador valem na hora, entre um segundo e outro, na ordem em que foram dadas. O registro guarda cada ordem aceita
com o segundo e a posição dela.

**A alma não muda.** O jogo usa o que `soul.js` já exporta: `new$`, `second`, `carry`, `feed`, `next_life` e `look`. Falta uma
função que só lê e diz, para **todos** os lugares, os golpes, o tempo vivido, a calma e a confiança. Ela entra em
`viva_live.gleam` e na lista de exportações do pacote que vai para o navegador.

**Sorte:** o jogo não usa `Math.random`. Chuva, passado, velhice, estrada e cada alma têm sorteios separados. A alma compilada
usa `Math.random` em vetores que não mexem no humor, e `site/test/game.mjs` já os deixa de fora. Por isso, duas partidas são
iguais quando `view`, ordens e fatos são iguais, e não a memória inteira da alma.

**Peso:** uma partida inteira roda em 2 a 5 s neste computador, conforme a carga dele. No Chrome, com o processador 6 vezes mais
lento, a página nunca parou por mais de 33 ms durante um pulo. Falta medir num celular de verdade.

## Quando algo falha

- A alma não carrega: mensagem curta e botão de tentar de novo.
- Ordem impossível: nada acontece, e a resposta diz o motivo.
- A aba sai da frente: o jogo pausa.
- O registro é de outra versão das regras: `replay` não repete. A página desta versão só copia o registro, não abre um.

## Testes

No Node, em `site/test/village.mjs` (as regras) e `site/test/village-matches.mjs` (partidas inteiras). A página tem o dela, no
navegador, em `site/test/village-page.mjs`.
- A mesma semente com as mesmas ordens dá a mesma partida, e `replay` também.
- Dar ordens, uma por segundo ou todas em pausa, e pular ou não pular, leva ao mesmo resultado quando as ordens caem no mesmo
  segundo.
- O herdeiro começa com exatamente a calma que faltava.
- A conta do tempo que falta bate com a alma: um segundo antes a confiança está abaixo de 0,95, e no segundo certo não está
  mais.
- Em nenhuma partida alguém apanha ou está no caminho debaixo de chuva.
- Sem ordens, todo medo termina do tamanho que começou.
- Nenhuma ordem muda o humor na hora em que é dada.
- Em 40 sementes, só de gerar o começo: 12 moradores, 4 herdeiros, 4 idosos e medos de 1 a 10 minutos.
- Cada recusa da tabela acontece, e não muda nada.
- Na média de 6 sementes fixas, olhar idade e medo salva pelo menos 8 vidas a mais que não ajudar, e pelo menos 3 a mais que
  curar sempre o medo maior.

## A versão jogável

`site/village/play.html`, fora do site publicado. Três linhas de texto por morador:
1. O nome, como se sente agora e, se é idoso, quanto ainda vive. O que se vê nas almas de verdade: em casa quase todos ficam
   bem, mesmo com medo, e é no abrigo que lembram dos golpes. A palavra é lida a cada 3 s e tem folga para não piscar.
2. Do que tem medo, quanto falta e onde está.
3. O que o abrigo daria: "perde o medo em 3:45", "morre antes e deixa 0:55", "no fim, ainda faltam 0:42", ou quando a chuva deixa
   sair. Para quem já está lá, quando a vaga abre, contando a chuva. São fatos, não conselhos: a pessoa compara gente, não contas.

Em cima, o relógio, quantos ainda vão chegar e a previsão de cada lugar, numa faixa que mostra a partida inteira e o agora. No fim,
uma história por família, com as duas vidas juntas, e quanta calma o vilarejo viveu, que conta também a cura pela metade. Botões para as
duas ordens, pausa e pular. Funciona com teclado e no celular. Nada de mapa nem desenho.

Depois, você e mais 3 a 5 pessoas jogam. Queremos saber:
1. Sem explicação, a pessoa entende quem ajudar primeiro?
2. Ficou parado demais, mesmo com o botão de pular?
3. Alguém olha a previsão? A faixa ajuda?
4. O fim faz diferença para ela?
5. Quer jogar de novo?
6. Alguém escolheu por causa de como a pessoa se sente, e não só pelos números?

## Fora desta versão

- Gráficos, Phaser, som e página pública em três idiomas.
- A próxima partida começar com os herdeiros desta. É o próximo passo natural, se esta for boa.
- A notícia que se espalha, o humor de um morador contagiar os outros, e amizades.
- Fases e dificuldades.
