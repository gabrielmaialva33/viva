# 4. Experimentos

> **Correção, dezembro de 2026.** A primeira versão desta seção tinha números que nenhum log, script ou commit do repositório sustenta, e alguns contradizem o código. Eles foram retirados; a seção 4.5 traz a lista. Todo o resto desta página foi executado de novo a partir do histórico do git. As execuções não tiveram pré-registro.

## 4.1 Configuração

| | Treinador A: NEAT (QD v6) | Treinador B: rede fixa (QD v10) |
|---|---|---|
| Código | commit `75ee4b6` | commit anterior ao `ac23d77` |
| Física | Jolt | simulador 2D em Rust |
| População | 100 | 100 |
| Gerações | 100 | 300 |
| Tacadas por episódio | 3 | 3 |
| Sementes | 42 | 42 e de 1 a 9 |

A máquina tem um Intel Core i9-13900K (24 núcleos, 32 threads), 32 GB de RAM e uma NVIDIA RTX 4090, com Arch Linux, Gleam 1.20.0 e Erlang/OTP 28. Os treinadores antigos só foram alterados onde não compilavam mais, para aceitar uma semente e para avaliar genomas lado a lado. O [patch.py](../../../../../research/viva-qd/reproduce/patch.py) mostra cada alteração.

Para rodar tudo de novo:

```bash
make burn jolt
docs/research/viva-qd/reproduce/run.sh fixed
docs/research/viva-qd/reproduce/run.sh neat
docs/research/viva-qd/reproduce/run.sh throughput
```

## 4.2 Rede fixa

Dez sementes, 300 gerações. Os valores são média ± desvio-padrão.

| Condição | Episódios | Redes aleatórias distintas | Cobertura | Melhor fitness | QD-Score |
|-----------|----------|--------------------------|----------|--------------|----------|
| Como foi escrito | até 36,540 | no máximo 1,595 | 56.9% ± 4.0 | 59.5 ± 10.6 | 874 ± 67 |
| Sem o NES | 30,100 | 1,595 | 56.9% ± 4.0 | 59.5 ± 10.6 | 864 ± 72 |
| Busca aleatória, redes distintas | 30,100 | 30,000 | **80.0% ± 1.5** | **71.6 ± 5.6** | **2,537 ± 81** |

**O passo de gradiente não fez nada visível.** Com e sem o NES, a cobertura e o melhor fitness foram idênticos nas dez sementes. Só o QD-Score mudou, 1.2% na média.

**A busca aleatória se repetia.** A rede *i* da geração *g* usava a semente `s + 1000i + 5000g`. A rede 5 de uma geração é, portanto, a rede 0 da seguinte, e 95 de cada 100 redes já tinham sido avaliadas. Separar as gerações por 100,000 em vez de 5,000 resolve. Com isso, a cobertura subiu em todas as sementes, 23 pontos na média.

As perturbações do NES não se repetem de uma execução para outra, então o QD-Score da primeira linha muda um pouco a cada vez. As outras duas linhas são determinísticas. Dados brutos: [fixed_net.csv](../../../../../research/viva-qd/reproduce/fixed_net.csv).

## 4.3 NEAT

Uma execução com a semente 42:

| Geração | Melhor fitness | Cobertura | QD-Score |
|------------|--------------|----------|----------|
| 0 | 39.0 | 6% | 69 |
| 10 | 70.0 | 30% | 862 |
| 25 | 80.0 | 43% | 1,678 |
| 50 | 80.0 | 52% | 2,052 |
| 75 | 80.0 | 55% | 2,332 |
| 100 | 80.0 | 57% | 2,611 |

A grade final tem 57 elites, com fitness médio de 45.8 e mediana de 47.0. A mensagem do commit original traz 90.0, 41% e 1,587 para a mesma configuração. O Jolt foi recompilado desde então e o log daquela execução não foi guardado, então não dá para saber de onde vem a diferença.

É uma única execução, sem uma busca aleatória para comparar. Ela mostra que o treinador funciona, não que o NEAT seja melhor do que outra coisa. Dados brutos: [neat.csv](../../../../../research/viva-qd/reproduce/neat.csv).

## 4.4 Velocidade

Episódios por segundo pela chamada nativa do treinador B. Um episódio são três tacadas, cada uma com uma passagem pela rede. O tempo inclui converter os pesos das listas do Erlang. Os valores são a mediana de cinco medições, com a menor e a maior entre parênteses.

| Lote | 32 threads | 1 thread |
|-------|------------|----------|
| 100 | 31,407 (26,820 – 52,780) | 22,209 (17,249 – 22,954) |
| 500 | 42,984 (34,050 – 52,118) | 33,505 (22,626 – 36,212) |
| 1,000 | 68,946 (63,451 – 77,414) | 28,176 (27,840 – 28,607) |
| 2,000 | 68,143 (51,349 – 82,688) | 22,342 (22,081 – 26,985) |
| 4,800 | 63,855 (55,022 – 71,074) | 27,487 (27,216 – 27,543) |
| 8,000 | 55,967 (47,510 – 76,765) | 24,862 (24,813 – 25,527) |

Trinta e duas threads renderam só 1.3 a 3.0 vezes a velocidade de uma. Converter 867 pesos por rede a partir de listas é sequencial, e esse é o limite provável. A máquina estava em uso normal durante o teste, por isso a variação é grande. Dados brutos: [throughput.csv](../../../../../research/viva-qd/reproduce/throughput.csv).

Esse caminho não usa a GPU. A biblioteca tem kernels CUDA para a mesma física, e o teste de velocidade dela mostra que são mais rápidos que o processador, mas nenhum treinador os chama, e não encontrei nenhum teste que compare os resultados deles com os do processador. Por isso, não relato nenhum número de GPU.

## 4.5 Afirmações retiradas

| Afirmação anterior | O que encontrei |
|---------------|---------------|
| 320,000 avaliações por segundo em uma RTX 4090 | A avaliação roda em threads do processador. Não há registro da medição. |
| Aceleração de 50,000x sobre o NEAT em Python | A linha de base não tem script nem log. |
| QD v6: cobertura de 57.9%, QD-Score de 908.3 e melhor fitness de 92.8 em 50 gerações | 57.9% é a cobertura da QD v10 depois de 300 gerações. São 58 de 100 células; o programa cortava a casa decimal em vez de arredondar. Não encontrei nenhuma execução com os outros dois números. |
| Comparação de cinco variantes | Não há logs. Alguns valores diferem dos que estão nas mensagens de commit. |
| Fitness por grupo de comportamento | As médias dos grupos dão 23.8, contra 15.7 na grade inteira. |
| Recuperação de uma falha de NIF em 12 ms | Os treinadores não têm supervisor, e uma falha em uma NIF derruba a máquina virtual. |
| 27.6 bilhões de avaliações em 24 horas | É exatamente 320,000 × 86,400: uma conta, não uma medição. |
| Comparação com CMA-ME e PGA-MAP-Elites | Tarefas e máquinas diferentes, sem fonte para os números. |
