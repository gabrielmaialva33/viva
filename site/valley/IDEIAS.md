# Ideias para depois

## Terras que se abrem com o que o vale aprende (2027-01-01)

Partes do mapa ficam fechadas. Elas abrem quando o vale aprende a sobreviver naquele terreno, e só então dá para construir lá.
Um mapa básico para começar e outro avançado.

Um jeito de fazer isso com o que já existe:

- **Aprender é real.** Uma terra abre quando um número de pessoas perde o medo de um terreno parecido. O jogo já sabe quem sarou
  (`healed`), mas cada pessoa ainda precisa guardar o que aprendeu. Nada é comprado, e nenhum gesto muda uma alma.
- **Básico:** a ilha de hoje, com amoreiras e espinhos.
- **Avançado:** terras novas na beira da ilha ou nas ilhotas do fundo, cobertas de névoa até abrir. O barco já voa até lá.
- **Cada terra pede algo diferente**, e não só mais do mesmo. Por exemplo: neve (o teto precisa de pedra de sol), pântano (só com ponte),
  pedra alta (só com rampa).
- **Para decidir:** quantas pessoas abrem cada terra, se ela fecha de novo quando quem aprendeu morre, e como o medo herdado entra nisso.
- **Cuidado:** hoje a alma só conhece os lugares de `places.js`. Uma terra que fere de um jeito novo pede um lugar novo no kernel.

## Uma ecologia de verdade (inspiração: *Scavengers Reign*; para o v0.0.2)

Só a ideia entra: nada de copiar bichos, cenas ou desenhos da série. A regra que vale a pena aprender é que **nada no mundo é
enfeite**: cada ser vivo usa outro e é usado por outro, e quem olha com calma entende o ciclo antes de alguém explicar.

- **Ciclos que se veem.** O corpo vira terra, a terra dá cogumelo, o cogumelo solta pó, o pó faz dormir, quem dorme ao relento
  atrai o corvo. Cada passo é uma cena curta que já se entende sem texto.
- **Simbiose.** Uma planta que só abre quando alguém canta perto. Um besouro que limpa a casca e, em troca, come o orvalho. Quem
  aprende a conviver ganha uma terra nova, e isso casa com as terras que abrem ao aprender.
- **Parasita.** Algo bonito que oferece fartura e toma a vontade. Com livre-arbítrio na premissa, perder a vontade é o maior horror
  do jardim. O jogador percebe pelo corpo e pelo canto, porque o kernel continua dizendo o que aquela alma sente.
- **Ferramenta viva.** Sem mãos, elas usam bichos e plantas: uma vagem que guarda água, uma lesma que carrega, um fungo que acende.
- **O mundo não é mau, só não liga.** O perigo vem de um ciclo que segue sem elas, e não de um vilão.

## Povos que discordam (para depois do v0.0.1)

Um vale pode se dividir, e o motivo é algo que **viveram**, e não a cor da casca: quem venera e quem odeia o mesmo deus, quem cresceu
nas amoreiras e quem cresceu nos espinhos, quem comeu do fruto e quem não comeu, duas canções que não se encaixam. Há fronteira,
roubo de orvalho, briga, exílio, refúgio e casamento entre os dois lados. O jogador pode acender a guerra, acabar com ela ou ser o
motivo dela. Cor de pele e povos de verdade ficam fora.

## Além do bem e do mal (inspiração: *Assim falou Zaratustra*; quase tudo para depois do v0.0.1)

Só as ideias entram, sem citar o livro na tela. No v0.0.1 fica a base: bênção e praga dizem o que o deus quis, e não o que veio.

- **Os valores são delas.** Com o tempo, um vale dá o próprio nome a cada gesto: onde o fogo abriu terra, o fogo é festa.
- **O deus que morre.** Um vale que sarou sem ajuda pode parar de olhar para cima. Não é ódio: elas não precisam mais. Pode ser o
  final mais bonito do jogo, e o jogador decide se aceita.
- **Três idades de uma alma.** Primeiro carrega o medo que herdou, depois diz não, e por fim brinca e inventa.
- **Eterno retorno.** No fim, a mesma ilha de novo, igual em tudo, porque a semente do mundo é a mesma. Só o deus pode mudar.
- **Quem desce da montanha.** Alguém que viveu longe volta com uma canção que ninguém conhece. Umas seguem, outras riem.

## Um deus que só influencia (para depois do v0.0.1)

O deus mexe no mundo e nos corpos, e nunca na vontade. O que sobra dele no vale é o que contam.

- **Sinais, e não ordens.** O jogador deixa um sinal (um arco de luz, uma pedra que cai sem ferir, uma chuva fora de hora), e cada
  uma entende do seu jeito, pelo que viveu.
- **Histórias que passam adiante.** Quem viu conta para quem nasceu depois, e a história muda no caminho. Gente que nunca viu o
  deus acredita no que ouviu, mesmo que não tenha sido assim.
- **Quem fala em nome do deus.** Alguém diz que entendeu o sinal. Pode estar errado, e o vale pode seguir mesmo assim.
- **Duas leituras do mesmo gesto** dividem o vale. É daqui que nascem os povos que discordam.
- **Costumes.** Uma história repetida vira costume (não comer do fruto, cantar antes da chuva), e alguém sempre pode quebrar.

## Enquanto você não estava (para depois do v0.0.1)

O vale continua vivendo enquanto o jogador está fora, por um tempo curto e com um resumo na volta: quem nasceu, quem brigou, quem
rezou e não teve resposta. A ausência do deus também é um gesto, e elas lembram.

## As outras no kernel (depois do jogo; é pesquisa da VIVA, e não do jogo)

Hoje a alma sente lugares e o próprio corpo, e a inveja, a amizade e a fé são memórias das regras do vale. Quando as regras estiverem
provadas, levar apego, inveja e luto para o Gleam, com testes, e medir como nos outros experimentos o que isso faz com uma sociedade.

## Trazer de volta a ilha trocada

Quando chega um vale de fora no lugar de um daqui, o de antes continua guardado no navegador (`aside` em `keep.js`), mas nenhum
botão o traz de volta. Falta a tela.

## Cada uma com o seu dia (rotina e ritmo; em medida)

Cada uma acorda, come, bebe, colhe, passeia, visita quem gosta, canta junto no fim da tarde e dorme de noite. O que faz agora vem do
que precisa, da hora, da distância, do costume e de quem está lá. Os relógios se puxam pelos laços, e a aldeia entra no mesmo passo.
O código está pronto fora do jogo (`routine.js`, com os encaixes em `tools/routine-hooks.mjs`), e ainda sem testes dele.

**O que as medidas disseram** (seis sementes, 6 anos, quem joga com cuidado, anos 4 a 6):

| | Em paz | Pior semente | Foram embora | Idas à colheita |
|---|---|---|---|---|
| sem rotina | 63% | 41% | 19 | 1605 |
| com rotina | 61% | 47% | 53 | 1160 |

- **Já dá para reconhecer cada uma pela hora.** Na mesma hora, em dias diferentes, a mesma está no mesmo lugar em 28% a 53% das
  vezes. Duas diferentes, na mesma hora, em 1% a 2%.
- **Por que ficou fora.** A paz quase empata, mas quase três vezes mais gente vai embora. O motivo mais provável é o orvalho: com o dia
  cheio, colhem menos, e falta para o moinho. Falta medir quem cuida só de uma.
- **Hora de dormir importa mais do que parece.** O corvo mergulha no começo da noite. Na primeira versão havia muita gente fora, em
  grupo na árvore, e muitas viam a morte. Com quase todas em casa antes, menos gente perdeu a paz por ter visto: 54 vezes, e eram 132
  (entre as duas medidas a trégua também mudou).
- **O passo ficou igual demais** (0,82 a 0,94, onde 1 é todas juntas). O ritmo precisa de mais diferença entre quem acorda cedo e quem
  acorda tarde, para os encontros serem pequenos e não um desfile.
- **Próximo passo:** elas aprendem. Cada uma nasce com uma vontade diferente de colher, e colher, passar fome ou ver a casa vizinha com
  comida muda essa vontade. Vai por cima dos casais e do luto, que já estão no jogo.
