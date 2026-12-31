# Renascimento: lembrar de uma vida ajuda na próxima?

Data: 2026-12-31 · Código: `568b13c` · Comando: [`run.sh`](../../../../../experiments/rebirth/run.sh) · Critérios: [`prereg.md`](prereg.md)

Até aqui, uma alma renascia com o último sentimento da vida anterior e a memória vazia.
Saída bruta: [`lives.csv`](../../../../../experiments/rebirth/lives.csv).

```bash
gleam run -- lives --seeds=160 --first-seed=301   # about a minute on 24 cores
```

<!-- live: rebirth -->

## Mecanismo

- As 32 lembranças mais fortes passam para a vida seguinte (`VivaConfig.legacy`, 0 deixa o passado vazio).
- Elas mantêm a idade. O nascimento é o instante zero da nova vida, então as lembranças têm data anterior a ele
  e as feridas antigas não se abrem de novo.
- O que ela aprendeu sobre a segurança de cada lugar também passa para a vida seguinte ([cura](../healing/report.md)).
  Senão, ela herdaria o medo sem a cura.
- Quando uma vida acaba, só as lembranças formadas nela chegam ao coletivo. As herdadas já foram compartilhadas.
- O karma total continua partindo da seed da nova vida, então as lembranças herdadas não afetam a libertação.

## Experimento

160 seeds inéditas, 8 almas, uma primeira vida de 30 minutos simulados, igual em todos os grupos, e mais 30
minutos com ou sem a herança. As almas que morrem na segunda parte renascem na hora. No mundo *invertido*, os
lugares seguros e os hostis trocam de papel no renascimento, então tudo de que ela se lembra está errado. Anotei
os critérios antes da rodada e não mudei nenhuma constante depois dela.

| Critério | Efeito da herança | |
|---|---|---|
| Mesmo mundo: menos tempo em lugares hostis nos primeiros 10 minutos, t < -4 | -3.7 ± 0.3 pontos, t = -11.4 | passou |
| Mesmo mundo: menos ferimentos nos primeiros 10 minutos, t < -4 | -6.1 ± 0.6 por hora, t = -9.9 | passou |
| Sem espiral de mortes: aumento de mortes por alma-hora abaixo de 0.15 (limite de 95%) | 0.148 (mesmo), 0.119 (invertido) | passou por pouco |
| Mundo invertido: aumento de tempo em lugares hostis nos últimos 15 minutos abaixo de 2 pontos (limite de 95%) | 1.5 ± 0.3, limite 2.2 | **falhou** |

| | Mesmo mundo, sem passado | Mesmo mundo, com herança | Invertido, sem passado | Invertido, com herança |
|---|---|---|---|---|
| Tempo em lugares hostis, primeiros 10 minutos | 19.9% | 16.2% | 19.6% | 29.9% |
| Tempo em lugares hostis, últimos 15 minutos | 25.5% | 24.8% | 25.3% | 26.8% |
| Ferimentos por hora | 40.9 | 37.8 | 40.7 | 49.2 |
| Mortes por alma-hora | 0.89 | 0.95 | 0.88 | 0.90 |

## Interpretação

- O passado ajuda quando o mundo ainda é aquele de que ela se lembra, sobretudo no começo da nova vida.
- Quando o mundo muda, o passado custa cerca de três vezes o que poupa: ela se sente em casa nos lugares errados.
  Ao longo da vida, ela desaprende a maior parte do que está errado, mas não tudo.
- Não vi espiral de mortes. Não houve mudança mensurável no número de mortes, mas não dá para descartar um aumento
  de até cerca de 0.15 por alma-hora (17%).
- A inversão completa é o pior caso, não um caso típico.
- Num piloto com 4 seeds, 8 lembranças quase não fizeram diferença e 128 não foram claramente melhores que 32.
- O programa do experimento verifica se houve morte uma vez por segundo, e o supervisor, a cada tick. Por isso,
  o programa deixa passar algumas crises muito curtas. É assim em todos os grupos.
