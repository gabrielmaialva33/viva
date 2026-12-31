# Ressonância: pré-registro

Data: 2026-12-31. Ainda não rodou. Dados exploratórios: [`exploratory/`](../../../../../experiments/resonance/exploratory/NOTES.txt).

**Pergunta.** Almas em estados parecidos mudam a vida umas das outras? E, se a companhia importa, é porque as outras têm
uma história com ela ou porque respondem a ela?

```text
Fixado em 2026-12-31T19:29:13-03:00, antes de rodar qualquer uma das seeds abaixo e antes de o quinto braço existir.

DESENHO
2880 seeds em três blocos: 430000-430959, 530000-530959, 630000-630959. Oito almas por seed, 1800 s a 10 Hz.
Regra em teste: Graded(reach 0.25, gain 0.03). Todo o resto é como na rodada exploratória.
Cinco braços com os mesmos sorteios no mundo e o mesmo ruído:
  off       ninguém ouve ninguém
  exact     a regra do coordenador: pelo menos dois dos quatro tokens do glyph iguais
  graded    ela ouve as outras sete, e elas a ouvem
  shuffled  regra graduada, ouvindo o grupo da seed + 2000000, que nunca a ouve
  replay    regra graduada, ouvindo uma gravação das suas próprias sete parceiras, com 60 s de atraso
Replay: a gravação é o braço graded da mesma seed, sem ninguém ferido. No segundo t ela ouve o segundo t da gravação
enquanto t <= 60, e o segundo t - 60 depois disso, tick a tick. Nunca ouve a própria gravação. Quem morreu na gravação se
cala.
Cada braço tem um campo gêmeo. Nele, a primeira alma viva aos 600 s leva três ameaças de 0,8, aos 600, 602 e 604 s.
A gravação e as estranhas são as mesmas nos dois gêmeos.
O trauma da rodada exploratória também roda em todos os braços. A gravação dele é o grupo graded que ninguém fere, desde
o primeiro segundo do aquecimento e com o mesmo atraso.

UNIDADES
Elegibilidade: o par dirigido. Oito almas formam 56. Um par é elegível com distância < 0,25 no espaço PAD.
Resposta a uma ferida: o par dirigido da alma ferida para cada uma das outras sete.
Inferência: a seed. Os pares de uma seed não são independentes e nunca contam como evidência separada.

PRIMÁRIA
Métrica de Q1 a Q4: hostile_share, a fração do tempo de vida passada em lugares hostis. Pareada por seed.
  Q1  exact - off         a regra exata equivale a nenhuma ressonância?        Esperado: equivalente.
  Q2  graded - off        a ressonância graduada muda isso?                    Sem direção esperada.
  Q3  graded - shuffled   uma parceira real difere de uma estranha?            Sem direção esperada.
  Q4a graded - replay     importa que elas respondam a ela agora?              Sem direção esperada.
  Q4b replay - shuffled   a história em comum importa quando ninguém responde? Sem direção esperada.
Métrica de Q5: moved, o quanto a ferida moveu uma ouvinte. É a distância PAD entre a ouvinte do gêmeo ferido e a mesma
ouvinte do gêmeo poupado, em média nos segundos 605-664, enquanto viva nos dois. Só no braço graded.
  Q5  moved(elegíveis) - moved(far)   um estado parecido transmite mais?       Esperado: positivo.
Faixas de Q5, lidas no fim do segundo 604: a menor de duas distâncias a partir da ouvinte do gêmeo poupado, uma até a
alma ferida como ficou e outra até ela como estaria se poupada.
  near < 0,125 <= middle < 0,25 <= outside < 0,5 <= far.    Elegíveis = near e middle.
Um par conta se as duas almas estão vivas nos dois gêmeos aos 604 s e têm depois um segundo de vida em comum.

INTERVALOS E MULTIPLICIDADE
Seis contrastes, Bonferroni: cada um recebe um intervalo bilateral de 1 - 0,05/6 = 99,17%. Os seis valem juntos a 95%.
Q1 a Q4: t de Student com 2879 graus de liberdade sobre as diferenças pareadas.
Q5: diferença das duas médias agregadas. Erro padrão por jackknife, retirando uma seed por vez, com o mesmo t.
Toda afirmação abaixo decorre de um intervalo, então não é preciso outra correção.

LEITURA, Q1 a Q4. Margem: 0,005 (0,5 ponto percentual) para cada lado.
  ABSENT      dentro de (-0,005, +0,005) e contém o zero
  SMALL       dentro de (-0,005, +0,005) e exclui o zero
  LARGE       inteiro além da margem, de um lado
  PRESENT     exclui o zero e cruza uma margem
  UNRESOLVED  contém o zero e alcança uma margem

DECISÃO. Cada pergunta tem a sua resposta. Não há veredito geral.
Q1  ABSENT ou SMALL: equivalente. LARGE: não equivalente. Caso contrário, INCONCLUSIVO.
Q2  LARGE: mudança que importa. PRESENT: mudança de tamanho não resolvido. SMALL: mudança abaixo da margem.
    ABSENT: nenhuma mudança que importe. UNRESOLVED: INCONCLUSIVO. O sinal é relatado.
Q3  Mesma leitura de Q2.
Q4  "Sim" é SMALL, PRESENT ou LARGE. "Não" é ABSENT.
    a sim, b não: as parceiras importam porque respondem.  a não, b sim: a história em comum basta.
    ambos sim: os dois contam, com seus sinais.            ambos não: nenhum muda o comportamento além da margem.
    qualquer UNRESOLVED: INCONCLUSIVO.
Q5  Intervalo acima de zero: estados parecidos transmitem mais. Abaixo: transmitem menos. Contém o zero, ou menos de 200
    pares em um dos grupos: INCONCLUSIVO. Não há margem, então Q5 nunca pode mostrar equivalência.

CONDIÇÃO DE SIMILARIDADE
eligible_share: pares dirigidos com distância < 0,25 no fim de cada segundo, sobre todos os pares dirigidos de almas vivas.
A média entre seeds deve ficar entre 0,10 e 0,50 em off e em graded.
Se não ficar, Q2 a Q5 são INCONCLUSIVAS sobre similaridade e são relatadas só como efeitos desta regra. Q1 não depende
disso.

SECUNDÁRIAS. Uma segunda família de seis, com os mesmos intervalos de 99,17%. Não pode mudar nenhuma resposta acima.
  others_mood_at_once, ferido - poupado, graded     esperado negativo
  others_hostile_change, ferido - poupado, graded   esperado dentro de (-0,005, +0,005)
  place_contrast, graded - off                      esperado negativo
  recovery_seconds, graded - off                    esperado negativo (trauma de quatro almas: não trata de similaridade)
  harms_per_hour, graded - off                      sem direção esperada
  harms_per_hour, graded - shuffled                 sem direção esperada
Todo o resto é descritivo: frequência, intensidade, duração, influence, partner_distance, others_elsewhere, sobrevivência,
memórias, e também moved e a dose recebida da alma ferida em cada uma das quatro faixas.

VALIDADE
As 2880 seeds, uma vez cada, nos cinco braços, com todas as métricas citadas acima, exceto as descritivas. Sem isso, não
há veredito.
Em off, shuffled e replay, tudo o que uma ferida muda nas outras é exatamente zero. Sem isso, não há veredito.
Shards repetidos são idênticos byte a byte em todos os nós usados. Sem isso, não há veredito.

CONDUTA
Uma rodada. Nenhum resultado é lido antes de todos os shards terminarem. Nenhuma seed entra ou sai e nenhuma constante
muda depois. Um shard que quebrar roda de novo com as mesmas seeds, e a quebra é relatada.
```

## Por que o alcance é 0,25

Com alcance 1,0, a regra graduada disparou em 99,4% dos pares. Ela mal separava estados parecidos de diferentes, então
seus efeitos exploratórios podem ser os da companhia em geral. Aquele alcance nunca foi calibrado.

O [`design.py`](../../../../../experiments/resonance/design.py) escolhe o novo só a partir de distâncias emocionais. Essa
parte não lê nenhum desfecho.

- **Pelos dados.** Sem acoplamento, duas almas ficam em média a 0,403 uma da outra. As rodadas com alcance 0,5, que ainda
  tornavam 80% dos pares elegíveis, dão a forma da distribuição. Três famílias foram ajustadas: gama, Weibull e
  lognormal. Nas três, 0,25 é o maior múltiplo de 0,05 que deixa no máximo um terço dos pares elegíveis: de 22% a 30%.
- **Pela própria regra.** Duas almas iguais que nada perturba se afastam só pelo ruído. Metade do tempo elas estão a menos
  de 0,243. Então "parecido" quer dizer mais ou menos tão perto quanto duas cópias não perturbadas da mesma alma.

A fração é uma estimativa, porque a distribuição em 0,25 nunca foi observada. Por isso existe uma condição a cumprir.

## Por que o ganho continua em 0,03

O ganho diz com que força uma parceira puxa. Em 0,03, sete parceiras no mesmo estado puxam mais ou menos com a força do
temperamento dela. Mantê-lo muda uma coisa de cada vez.

O preço é uma dose mais fraca: com menos pares, e cada um menos próximo, o grupo puxa cerca de dez vezes menos do que com
alcance 1,0. Uma ausência de efeito valerá para esta dose, não para uma ressonância mais forte. Um ganho maior juntaria
as almas e poderia saturar a regra de novo, e nenhum dado existente diz quanto.

## Por que a gravação tem atraso

Estas almas não têm personalidade própria. Começam iguais e diferem no primeiro lugar e na sorte. Isso deixa poucas
formas de fazer o replay de um grupo:

- Com a mesma sorte e sem atraso, ela ouviria exatamente o que ouve em `graded`. Os braços seriam idênticos.
- Com outra sorte, a gravação seria um grupo de estranhas. Seria igual a `shuffled` por construção.

O atraso evita os dois casos. As parceiras gravadas viveram com ela, a ouviram e carregam marcas do que lhe aconteceu, mas
não podem responder ao que ela sente agora. "Identidade", aqui, é essa história em comum e nada mais profundo.

Sessenta segundos são seis vezes os 10 s em que um humor volta à linha de base, e cerca de duas estadias em um lugar (32 s
em média). Também são pouco perto dos 1800 s do campo, então uma deriva lenta quase não pesa.

## Por que estas margens e faixas

Meio ponto são nove segundos dos 1800. Em um lugar hostil vem um golpe a cada 20 segundos, então isso é menos de meio
golpe, dos 21 que uma alma leva. É a margem do [experimento de herança](../inheritance/prereg.md).

As faixas dividem o alcance ao meio e deixam um intervalo antes de `far`, porque um par logo fora do alcance pode entrar
nele durante o minuto. Não se espera ordem entre near e middle: o puxão é a proximidade vezes a distância, então é fraco
nas duas pontas. A ferida é atribuída pelo desenho, mas a distância não. Q5 diz onde o efeito está, não que a similaridade
o causa.

## Por que 2880 seeds

O tamanho usa só a dispersão das diferenças exploratórias, nunca a média. Em `graded - shuffled`, a mais larga, o desvio
padrão é de 3,12 pontos, e o limite superior de 95% dele é 3,44. Isso foi com alcance 1,0. Com 0,5 foi menor: 2,39.

| Diferença verdadeira | Chance de excluir o zero | Chance de cair dentro da margem |
|---|---|---|
| 0 | 0,8% | acima de 99,9% |
| 0,125 ponto | 24% | 99,9% |
| 0,25 ponto | 89% | 89% |
| 0,375 ponto | 99,9% | 24% |
| 0,5 ponto, a própria margem | acima de 99,9% | 0,4% |

Com 2880 seeds, uma diferença de metade da margem é encontrada, e também demonstrada pequena, nove em cada dez vezes.

- A calibração acrescentou Q5. Seis contrastes em vez de cinco alargam os intervalos em 2%, e o tamanho fica o mesmo.
- O alcance menor tirou dos efeitos exploratórios o valor de guia. Por isso Q2 e Q3 perderam a direção esperada: o tempo
  hostil subiu 2,3 pontos com alcance 1,0 e caiu 0,6 ± 0,4 com 0,5.
- Não existe dispersão para `replay`. Supõe-se que não seja maior que a de `graded - shuffled`.
- Nenhum par foi gravado um a um, então Q5 não tem estimativa de poder. São no máximo 20.160 pares.

## O que já se sabia

A [rodada exploratória](../../../../../experiments/resonance/exploratory/NOTES.txt) e sua varredura já tinham sido lidas,
desfechos incluídos, quando isto foi escrito. Esta rodada não testa o que elas mostraram com alcance 1,0. Aqueles efeitos
continuam exploratórios.

## Seeds

Nenhum fluxo destas seeds se sobrepõe a um já usado, contando os acréscimos de 500.000 (trauma), 2.000.000 (estranhas) e
ambos. Usadas até agora: 1-20, 77, 101-140, 201-240, 301-460, 9000-9303, 9400-9403, 9500-9659, 20000-20007, 20100-20139,
20200-20359, 110000-110959, 210000-210959 e 310000-310959.

## Ordem de congelamento

1. **Critérios.** Este arquivo e o `design.py`, com os hashes em
   [`confirmatory/ORDER.txt`](../../../../../experiments/resonance/confirmatory/ORDER.txt). Vale o texto em inglês.
2. **Código.** O braço `replay`, `eligible_share`, `moved` e os pares por faixa ainda não existem. Eles entram atrás de
   uma nova flag, para que os comandos publicados imprimam o que imprimem hoje. Antes do congelamento só são permitidas
   estas checagens, em seeds já usadas:
   - os quatro braços antigos dão os mesmos bytes de antes, e `exploratory/run.sh` ainda dá `seeds.csv`;
   - um replay sem atraso é igual a `graded`, e com 60 s é igual a `graded` durante os primeiros 60 s;
   - em `replay`, uma ferida não muda nada nas outras.

   Ninguém calcula um contraste com `replay`, nem nada com alcance 0,25, antes do passo 5.
3. **Análise.** Um script que aplica este arquivo, testado com números inventados.
4. **Congelamento.** O commit, o hash da análise, o manifesto dos arquivos em cada nó e o mapa dos shards entram em
   `ORDER.txt`. Este arquivo precisa estar no GitHub, com o hash do passo 1, antes do primeiro shard.
5. **Rodada**, quando Gabriel autorizar.

Se o passo 2 ou 3 mostrar que algo aqui não pode ser feito como está escrito, a mudança é registrada em `ORDER.txt` com o
motivo, antes do passo 4.

Ponto de partida, em SHA-256, exceto os objetos git:

```text
commit                              47d88a77edc8001ef157be3e2c0670c03c21a51c
git tree de src/                    8c18511738f11efce6c6206b7ac1d60d169426a8
manifest.toml                       7eb5837126851dad7db0d84e9e9e3ef7ff3ee84d2f2101574525adcd7bc4637f
experiments/resonance/design.py     1399f65e1affb799642ce1af3a45fcf23724a09bf79d6ea00c42bdebe3f666ce
exploratory/seeds.csv               d83f168eeca476fe9c7bb6a69f18c50d9f969c2f12571dae6639e5f1164a5887
exploratory/seeds-gain-0.1.csv      412606deb72eb0b9062ac3f766c7f67f6c85686070e0754df44cc39b0fbe1ada
exploratory/sweep.csv               4ff104cc3a62670487aa9244ff582b6bad9700efd694fe922c30fd215928daa9
```
