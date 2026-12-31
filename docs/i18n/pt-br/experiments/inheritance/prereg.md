# Herança: pré-registro

Data: 2026-12-31. Valores brutos: [`confirmatory/`](../../../../../experiments/inheritance/confirmatory/seeds.csv).

**Pergunta.** Faz diferença o passado herdado ser dela? Se o passado de outra alma funciona igualmente bem, o que passa
de uma vida para a outra é conhecimento do mundo, não continuidade pessoal.

```text
Fixado em 2026-12-31T17:06:18-03:00, antes de rodar qualquer uma das seeds abaixo.

DESENHO
Comando por shard: inheritance --seeds=32 --first-seed=<primeira> --per-seed. Código: commit ae57afb.
2880 seeds em três blocos: 110000-110959, 210000-210959, 310000-310959. Oito almas por seed.
Uma primeira vida de 1800 s e depois uma segunda de 1800 s em cada braço (empty, own, other, shuffled, places) e em
dois mundos (same, swapped), passando por morte, bardo, Creator e renascimento.
O passado é copiado uma vez, no fim da primeira vida, e entregue de novo a cada morte seguinte.

PRINCIPAL
Métrica: early_hostile_share, a fração dos primeiros 600 s da segunda vida passada em lugares hostis.
Contraste: other menos own, pareado por seed. A seed é a unidade de análise.
Margem: 0.005 (0,5 ponto percentual) para cada lado, nos dois mundos.
Teste: TOST pareado, t de Student com n - 1 graus de liberdade, 5% de cada lado. Passa quando o intervalo de 90% da
diferença média fica estritamente dentro de (-0.005, +0.005).

DECISÃO
Os dois mundos passam: own e other são equivalentes dentro da margem.
Só um mundo passa: INCONCLUSIVO. Isso não é equivalência, seja qual for o resultado do outro mundo.
Nenhum mundo passa: INCONCLUSIVO. Se o intervalo de 95% de um mundo excluir o zero, essa diferença também é relatada.
Os dois mundos precisam passar, então o nível não exige correção por serem dois testes.

VALIDADE
As 2880 seeds precisam estar presentes, uma vez cada, com todas as métricas. Senão, não há veredito.
Os shards repetidos precisam ser idênticos nos dois nós, byte a byte. Senão, não há veredito.
Dois braços que não fazem nada também seriam equivalentes, então own menos empty é relatado junto do veredito.
Todo o resto do CSV é descritivo e não tem critério.

CONDUTA
Uma única rodada. Nenhum resultado é lido antes de todos os shards terminarem. Nenhuma seed é acrescentada ou retirada
e nenhuma constante muda depois dela.
Um shard que quebrar roda de novo com as mesmas seeds, e a quebra é relatada.
```

## Por que esta margem

Meio ponto são três segundos dos primeiros dez minutos. Num lugar hostil vem um golpe a cada 20 segundos, em média,
então três segundos são 0,15 golpe por alma, e uma recém-nascida leva cerca de seis nesse tempo. Uma diferença menor que
essa não tem significado prático para a vida dela.

A margem também é rigorosa perto do que a herança vale: cerca de um sétimo dos 3,7 pontos medidos, com outras seeds, no
[experimento do renascimento](../rebirth/report.md).

Gabriel definiu a margem. Uma [rodada exploratória](../../../../../experiments/inheritance/exploratory/NOTES.txt) já
tinha sido relatada, com a diferença entre `own` e `other`, então a escolha não foi cega a ela. Essa diferença não faz
parte do raciocínio acima. O que protege o teste é a margem ter sido fixada antes de rodar as seeds novas.

## Por que 2880 seeds

O tamanho usa só a dispersão das diferenças exploratórias: desvios padrão de 2,98 pontos (mesmo mundo) e 6,16 (trocado).
Por cautela, usa os limites superiores de 95% dessas estimativas, 3,28 e 6,79.

| Diferença real nos dois mundos | Chance de os dois mundos passarem |
|---|---|
| 0 | 98% |
| 0,125 ponto | 91% |
| 0,25 ponto | 62% |
| 0,5 ponto no mundo trocado, a própria margem | no máximo 5% |

## Seeds

- Nenhuma dessas seeds aparece em outro experimento, piloto ou teste. Usadas até aqui: 1-20, 77, 101-140, 201-240,
  301-460, 9000-9303, 9400-9403 e 9500-9659.
- A seed `s + 1000` reutiliza na primeira vida o ruído que a seed `s` tem na segunda. Por isso cada bloco tem menos de
  1000 seeds, e os blocos ficam a 100.000 de distância. Eles só se sobreporiam depois de cem vidas.

## Onde roda

Dois nós, só CPU, pelo `gato-cluster`. O [`plan.csv`](../../../../../experiments/inheritance/confirmatory/plan.csv) liga
cada shard ao seu nó: 2304 seeds no `gato` (i9-13900K) e 576 no `acer` (i5-1335U). Quatro shards rodam nos dois.

- Os dois nós rodam os mesmos 1905 arquivos, incluindo o Erlang/OTP 28.5, conferidos com um manifesto antes de cada
  shard. O SHA-256 dele é `044735d0ee8c12ab6bf3a9d1522c54bd9e891257fb75b43c6ac333ea30b94e5e`.
- `libm`, `libc`, `libstdc++` e a versão do kernel também são idênticos.
- Antes de este arquivo ser fixado, os dois nós rodaram as seeds exploratórias 9500-9531 e deram os mesmos bytes da rodada
  original.

**Sem GPU.** Nenhuma das 307 funções que o experimento alcança é nativa, CUDA, Nx ou EXLA, e na execução ele não carrega
nenhuma biblioteca de GPU. O código de GPU deste repositório treina redes e simula bilhar, então não havia nada
equivalente para comparar. Escrever uma versão para GPU agora mudaria o instrumento no meio do teste.

## Procedência

Este arquivo não foi commitado antes da rodada, porque commits não estavam autorizados naquele momento. A evidência da
ordem está em [`confirmatory/ORDER.txt`](../../../../../experiments/inheritance/confirmatory/ORDER.txt): o hash do
original em inglês e o início de cada shard.
