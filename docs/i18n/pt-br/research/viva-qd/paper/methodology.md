# 3. Metodologia

## 3.1 Arquitetura do sistema

O sistema tem duas camadas em uso e uma que ainda não está ligada:

```
Gleam on the Erlang VM   grid, selection, NEAT mutations, logging
        |
        v  native call (NIF, through Rustler)
Rust on the CPU          physics, fixed-network forward pass, fitness
        |
        v  not called by either trainer
CUDA                     batched networks, physics kernels, HRR
```

Um supervisor do OTP só reinicia um processo que falhou se ele foi iniciado sob esse supervisor. Os treinadores rodam como programas comuns, sem supervisão. O Rustler transforma um panic do Rust em erro do Erlang, mas uma falha dentro de uma biblioteca nativa, como um acesso inválido à memória, derruba a máquina virtual inteira.

## 3.2 A grade

Os dois treinadores usam uma grade de 10 x 10 com dois descritores de comportamento:

- **Dimensão 0**: ângulo da tacada. O treinador com NEAT usa o ângulo escolhido; o de rede fixa usa a direção da posição final da bola branca, vista do centro da mesa.
- **Dimensão 1**: taxa de espalhamento, a parcela das bolas que se moveram.

```
Algorithm 1: MAP-Elites Update
Input: grid G, genome g, fitness f, behavior b
Output: updated grid G

1. cell <- behavior_to_cell(b, G.size)
2. if cell is empty or f > G[cell].fitness:
3.     G[cell] <- Elite(g, f, b)
4. return G
```

Três números resumem uma grade: a **cobertura**, parcela das células preenchidas; o **melhor fitness**; e o **QD-Score**, soma do fitness de todas as elites. O fitness pode ser negativo, então uma célula nova pode reduzir o QD-Score.

## 3.3 Treinador A: NEAT (QD v6)

As redes começam com 8 entradas e 3 saídas e crescem por mutação. Cada geração cria 100 descendentes a partir das elites da grade. Um peso de novidade, que cai de 0.6 para 0.2 em 100 gerações, define a parcela dos pais tirada de células aleatórias; os outros vêm das cinco melhores. Do NEAT, só são usados o genoma e as mutações: não há cruzamento nem especiação.

| Mutação | Taxa |
|----------|------|
| Alterar pesos | 0.8 |
| Adicionar conexão | 0.05 |
| Adicionar nó | 0.03 |

A cada dez gerações, uma fase de aproveitamento cria dez mutantes de cada elite e fica com o de maior fitness. A ideia era fazer cinco rodadas, mas o código descarta cada rodada nova e avalia de novo os mesmos dez mutantes. A física roda no Jolt, com um mundo por episódio.

## 3.4 Treinador B: rede fixa (QD v10)

A rede tem camadas de 8, 32, 16 e 3 unidades, com 867 pesos no total. Cada geração é uma de duas fases, escolhida ao acaso:

- **Exploração (70%)**: 100 redes com pesos aleatórios são avaliadas e oferecidas à grade.
- **NES (30%)**: dez elites dão, cada uma, um passo de estratégias evolutivas naturais, estimado com 16 perturbações.

A função `burn_physics.evaluate_episodes` recebe a população inteira e devolve o fitness e o comportamento. Por dentro, o Rust simula os episódios em paralelo nas threads do processador com o Rayon, usando um pequeno simulador 2D.

## 3.5 Representações holográficas

O repositório também tem o HoloMAP, uma grade que codifica genomas como representações holográficas reduzidas (Plate, 1995) de 8,192 dimensões, e uma biblioteca de GPU para convolução circular. Nenhum dos dois treinadores medidos aqui usa essas peças, então não faço nenhuma afirmação sobre o valor delas.

## 3.6 Especificação do domínio

### 3.6.1 Estado (8 entradas)

| Entrada | Intervalo | Descrição |
|-------|-------|-------------|
| cue_x, cue_z | [-1, 1] | Posição da bola branca |
| target_x, target_z | [-1, 1] | Posição da bola-alvo |
| pocket_angle | [-1, 1] | Ângulo até a melhor caçapa, dividido por pi |
| pocket_dist | [-1, 1] | Distância até essa caçapa |
| target_value | [-1, 1] | Pontos da bola-alvo |
| balls_left | [-1, 1] | Bolas que ainda estão na mesa |

### 3.6.2 Fitness

Um episódio soma a recompensa das três tacadas. No treinador B:

```
+20 if the target ball is pocketed
+10 for each other ball pocketed
-15 if the cue ball is pocketed
 -3 if nothing is pocketed
 +0 to +5 for a cue ball near the center
```

O treinador A segue a mesma ideia, com termos a mais por se aproximar do alvo e por encaçapar bolas em sequência. Por isso, o fitness dos dois treinadores não pode ser comparado.
