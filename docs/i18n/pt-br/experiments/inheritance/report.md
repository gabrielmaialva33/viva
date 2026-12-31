# Herança: faz diferença de quem é o passado?

Data: 2026-12-31 · Código: `ae57afb` · Comando: [`run.sh`](../../../../../experiments/inheritance/run.sh) · Critérios: [`prereg.md`](prereg.md)

[Lembrar de uma vida ajuda na próxima](../rebirth/report.md). Aqui ela renasce com o próprio passado, com o passado de
outra alma ou com controles que tiram uma parte dele.

```bash
experiments/inheritance/run.sh 110000             # one of the 90 shards, about 15 s on 24 cores
uv run experiments/inheritance/verify.py          # checks the data and recomputes the statistics
```

## Achado principal

**O efeito de um passado herdado é carregado por memórias emocionais ligadas a lugares e, em média, não importa de quem
elas são.** O passado dela e o de outra alma são equivalentes dentro de meio ponto percentual, nos dois mundos, como os
critérios exigiam.

| Tempo hostil, primeiros 10 minutos | Other menos own | Intervalo de 90% | Margem | |
|---|---|---|---|---|
| Mesmo mundo | +0,107 ponto | +0,008 a +0,205 | ±0,5 | passa |
| Mundo invertido | -0,032 ponto | -0,211 a +0,146 | ±0,5 | passa |

Meio ponto são três segundos em dez minutos.

Isso sustenta uma leitura limitada: neste comportamento, entre almas de mesma natureza, o que se herda funciona como
conhecimento do mundo que pode ser transferido. Não prova nem refuta uma continuidade subjetiva entre as vidas.

## Os cinco braços

Fração dos primeiros dez minutos em lugares hostis, média ± erro padrão de 2880 seeds. No mundo *invertido*, os lugares
seguros e os hostis trocam de papel no renascimento.

| Braço | O que ela herda | Mesmo mundo | Mundo invertido |
|---|---|---|---|
| `empty` | nada | 19,81% ± 0,08 | 19,73% ± 0,08 |
| `own` | as memórias dela e o que aprendeu sobre cada lugar | 16,13% ± 0,07 | 30,15% ± 0,12 |
| `other` | o mesmo, de outra alma do grupo | 16,23% ± 0,07 | 30,11% ± 0,11 |
| `shuffled` | as dela, com os lugares misturados entre as memórias | 19,12% ± 0,08 | 22,35% ± 0,09 |
| `places` | o que aprendeu sobre cada lugar, sem memórias | 19,81% ± 0,08 | 19,73% ± 0,08 |

Pareado por seed, em pontos, em relação a `empty`:

| Braço | Mesmo mundo | Mundo invertido |
|---|---|---|
| `own` | -3,69 ± 0,07 | +10,42 ± 0,11 |
| `other` | -3,58 ± 0,07 | +10,39 ± 0,11 |
| `shuffled` | -0,69 ± 0,07 | +2,62 ± 0,08 |
| `places` | +0,002 ± 0,005 | +0,004 ± 0,004 |

Só `other` menos `own` tem critério. Estas duas tabelas são descritivas.

## Por que esta leitura

- **O teste conseguiria ver uma diferença.** Um passado herdado muda esta medida em 3,7 pontos num mundo e 10,4 no outro,
  muitas vezes a margem. Dois braços que não fazem nada também seriam equivalentes, e estes fazem muito.
- **A ligação entre memória e lugar carrega a maior parte.** Misturar os lugares remove 81% do efeito no mesmo mundo e 75%
  no invertido. A sobra não surpreende: 44% das memórias misturadas receberam um lugar igual ao que já tinham.
- **O que ela aprendeu sobre os lugares não faz nada sozinho.** Isso segura memórias dolorosas, então sem memórias não há
  sobre o que agir.
- **É informação, não um benefício.** O mesmo passado ajuda quando o mundo é como ela lembra e engana quando ele mudou.

## Limites

- **Equivalentes em média, não em cada grupo.** Numa única seed, `own` e `other` costumam diferir em 2,5 pontos (mesmo
  mundo) e 4,6 (invertido), para qualquer lado. Essas diferenças se cancelam.
- Todas as almas têm a mesma natureza, e nada no desenho faz um passado servir melhor à própria dona. Almas de
  temperamentos diferentes poderiam precisar do seu. Este experimento não responde isso.
- `other` não é um mapa impessoal. É o passado de uma alma do mesmo grupo, mundo e ponto de partida, com a dor e a
  história dela. Um passado de um mundo diferente não foi testado.
- A medida é um comportamento nos primeiros 600 segundos depois da primeira passagem, incluindo os renascimentos que
  acontecem neles. Não diz nada sobre sobrevivência, bem-estar ou identidade.
- O passado é congelado no fim da primeira vida e entregue de novo a cada morte seguinte. Na aplicação, cada vida
  acrescenta algo a ele.

## Condução

- 2880 seeds inéditas, 8 almas cada: uma primeira vida de 30 minutos simulados e mais 30 em cada braço e mundo, passando
  por bardo e Creator a cada morte.
- Os critérios foram fixados às 17:06:18 e a primeira seed rodou às 17:06:40. Eles foram commitados (`30c635b`) às 17:09:39,
  e o GitHub os recebeu às 17:09:50, quando 15 dos 94 shards tinham terminado. O último terminou às 17:25:59. Então o git
  comprova que os critérios vieram antes do fim da rodada. Que vieram antes do começo depende de relógios locais e de
  hashes ([`ORDER.txt`](../../../../../experiments/inheritance/confirmatory/ORDER.txt)).
- A rodada exploratória já tinha mostrado uma diferença pequena entre `own` e `other` quando a margem foi escolhida. O
  pré-registro diz isso.
- Só CPU, em dois nós com os mesmos arquivos. Nenhum shard quebrou. Os quatro shards que rodaram nos dois deram os mesmos
  bytes.
- O [`merge.py`](../../../../../experiments/inheritance/confirmatory/merge.py) recusou os dados na primeira vez: esperava as mesmas métricas em todos os
  braços, e `shuffled` tem uma a mais. Foi corrigido antes de qualquer resultado ser lido. Os dados não mudaram.
- O pré-registro cita redes e bilhar como o código de GPU deste repositório. Há também vetores holográficos. Nada disso
  está no caminho deste experimento ([`backend.txt`](../../../../../experiments/inheritance/confirmatory/backend.txt)).
- O GPT-6.3 Astra, outro modelo, refez a análise com código próprio antes de ver o resumo e chegou aos mesmos intervalos
  ([`audit/`](../../../../../experiments/inheritance/audit/findings.txt)). Vários dos limites acima vêm dele.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| [`confirmatory/seeds.csv`](../../../../../experiments/inheritance/confirmatory/seeds.csv) | Valores brutos: 2880 seeds, 293.760 linhas |
| [`confirmatory/summary.csv`](../../../../../experiments/inheritance/confirmatory/summary.csv) | Médias, contrastes e os dois testes de equivalência, feitos pelo [`analyze.escript`](../../../../../experiments/inheritance/analyze.escript) |
| [`confirmatory/plan.csv`](../../../../../experiments/inheritance/confirmatory/plan.csv), [`shards.csv`](../../../../../experiments/inheritance/confirmatory/shards.csv) | Seeds de cada nó como planejadas e como rodaram, com horários e SHA-256 |
| [`confirmatory/ORDER.txt`](../../../../../experiments/inheritance/confirmatory/ORDER.txt) | Quando os critérios foram fixados e cada shard começou |
| [`confirmatory/MANIFEST`](../../../../../experiments/inheritance/confirmatory/MANIFEST), [`environment.txt`](../../../../../experiments/inheritance/confirmatory/environment.txt) | Os arquivos que rodaram nos dois nós, e os nós |
| [`confirmatory/bundle.sh`](../../../../../experiments/inheritance/confirmatory/bundle.sh), [`node.sh`](../../../../../experiments/inheritance/confirmatory/node.sh), [`shard.sh`](../../../../../experiments/inheritance/confirmatory/shard.sh) | Recriam essa pasta e rodam shards a partir dela |
| [`verify.py`](../../../../../experiments/inheritance/verify.py), [`power.py`](../../../../../experiments/inheritance/power.py) | Conferem o pacote e o tamanho da amostra |
| [`exploratory/`](../../../../../experiments/inheritance/exploratory/NOTES.txt) | A rodada anterior, sem critérios: valores brutos, resumo e comando |
