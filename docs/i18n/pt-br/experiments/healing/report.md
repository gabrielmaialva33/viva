# Cura: ela aprende que um lugar ficou seguro?

Data: 2026-12-31 · Código: `eda7a18` · Comando: [`run.sh`](../../../../../experiments/healing/run.sh) · Critérios: [`prereg.md`](prereg.md)

A memória fez as almas evitarem os lugares onde se machucaram e fez o trauma durar onze vezes mais
([ablação de módulos](../module-ablation/report.md)). Também as manteve longe de lugares onde já não se machucavam.
Saída bruta: [`healing.csv`](../../../../../experiments/healing/healing.csv).

```bash
gleam run -- healing --seeds=40 --first-seed=201   # about a minute on 20 cores
```

<!-- live: healing -->

## Mecanismo

Nada se apaga. Para cada lugar, `viva/memory/safety` guarda quanto tempo ela viveu ali e quantos golpes levou.
Com esses dados, calcula quantos golpes deveriam ter vindo desde o último e não vieram:

    missed = blows / (exposure at last blow + 60 s) * calm exposure since then
    trust  = 1 / (1 + 1000 * exp(-missed))

Na hora de lembrar, `trust` tira o peso das lembranças *dolorosas* daquele lugar. As outras lembranças do
lugar mantêm o peso, e as dolorosas também mantêm o peso no banco.

- Só conta o tempo vivido no lugar. Ficar longe não ensina nada.
- Um novo golpe traz o medo de volta na hora, mesmo que seja fraco demais para virar lembrança.
- Com a cura, o humor nunca fica pior do que ficaria só com a lembrança.
- O medo herdado de outra vida também pode sarar, e a cura se herda junto com ele ([renascimento](../rebirth/report.md)).
- Nunca digo a ela se um lugar é hostil.
- `VivaConfig.healing: False` reproduz o comportamento anterior, byte por byte na saída de `modules`.

Meço a calmaria em relação à frequência de golpes de cada lugar porque um tempo de espera fixo só serve para uma
frequência. De 60 a 135 segundos de calma são um forte indício onde há golpes a cada 20 s, e quase nenhum onde há golpes a cada 100 s.

## Experimento

Os mesmos protocolos de campo e de trauma da ablação de módulos, 40 seeds inéditas, 8 almas, uma hora simulada.
Nos lugares hostis, a probabilidade de se machucar é de 0.05 ou 0.01 por segundo; nos mundos "ends", os golpes
param na metade do tempo. Anotei os critérios antes da primeira rodada e não mudei nenhuma constante depois dela.

| Critério | Resultado (seeds 201-240) | |
|---|---|---|
| O perigo acaba (0.05): mais tempo nos lugares antes hostis, t > 4 | +4.0 ± 0.6 pontos, t = 6.3 | passou |
| O perigo continua: aumento de tempo em lugares hostis abaixo de 1.5 pontos (limite de 95%) | 0.0 ± 0.1 (0.05) e 0.0 ± 0.1 (0.01) | passou |
| O perigo continua: a sobrevivência não cai, t > -2.5 | t = 1.2 e 0.2 | passou |
| O tempo de recuperação do trauma cai pelo menos pela metade | de 670 s para 445 s, -34% | **falhou** |
| Voltar ao lugar dói menos, t < -4 | de 0.116 para 0.000 | passou |

Tempo nos lugares antes hostis depois que o perigo acabou (0.05):

| Antes | Com cura | Sem distinguir lugares |
|---|---|---|
| 37.8% | 41.8% | 49.6% |

Esta é a segunda rodada. Na primeira (seeds 101-140), os vereditos foram os mesmos, com um efeito menor no primeiro
critério: +2.6 ± 0.6 pontos, t = 4.1. Uma revisão do código revelou erros na cura e em duas métricas. Depois das
correções, repeti a rodada com seeds novas.

## Interpretação

- Ela se cura onde fica, sem perda mensurável de segurança onde o perigo é real.
- A cura reduz em cerca de um terço (um quarto na primeira rodada) a distância até uma alma que não distingue
  lugares. O resto provavelmente vem da própria esquiva: uma alma que sai cedo acumula pouco tempo de calma, como
  na esquiva que protege o medo da extinção em pessoas (Lovibond et al. 2009). Não testei isso.
- Quando os golpes são raros (0.01), meia hora é pouco para aprender que pararam, e nada muda.
- Calmaria não é prova. Onde os golpes são independentes, nenhum tempo finito de espera distingue "ficou seguro"
  de "dei sorte"; a constante da razão de chances só determina com que frequência ela erra.
- Um mundo e um conjunto de parâmetros, como na ablação de módulos. Isso não diz nada sobre consciência.

## Referências

- Bouton & King (1983), renovação e reinstalação do medo extinto.
- Quirk (2002), a memória da extinção coexiste com a memória do medo.
- Lovibond et al. (2009), a esquiva protege o medo da extinção.
