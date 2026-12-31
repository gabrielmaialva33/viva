# 5. Discussão e conclusão

## 5.1 Discussão

### 5.1.1 O que a arquitetura mostrou

O pipeline Gleam-Erlang-Rust-CUDA mostra que a programação funcional e a aceleração por GPU não se excluem. Os principais pontos são:

**Segurança de tipos entre camadas**: a tipagem estática do Gleam detecta erros em tempo de compilação, enquanto o modelo de propriedade do Rust evita problemas de memória na camada nativa. Juntas, as duas linguagens oferecem garantias mais fortes do que cada uma por si só.

**Isolamento de falhas**: a supervisão do OTP garante que o sistema isole as falhas da GPU (falta de memória, travamentos do driver) e se recupere delas automaticamente. Isso é fundamental em experimentos evolutivos longos.

**Custo para quem programa**: a pilha de quatro camadas aumenta a complexidade, mas os pontos fortes de cada camada justificam o custo de integração. Um caminho para trabalhos futuros é investigar a compilação direta de Gleam para CUDA.

### 5.1.2 Eficácia das HRR

As representações holográficas reduzidas se mostraram úteis em três pontos:

1. **Codificação compacta do genoma**: vetores HRR de 8192 dimensões representam a estrutura do genoma de forma mais compacta do que a enumeração direta dos pesos
2. **Extração do comportamento**: as primeiras N dimensões fornecem descritores de comportamento relevantes sem a necessidade de definir as características à mão
3. **Operações adequadas à GPU**: a convolução circular com a cuFFT permite fazer o cruzamento holográfico rapidamente

Por outro lado, as HRR introduzem ruído de aproximação nas operações de dissociação. Constatei que a normalização periódica (a cada 10 gerações) evita o acúmulo de erros.

### 5.1.3 Como QD e NEAT se complementam

Ao combinar a seleção por QD com a evolução de topologias do NEAT, o método híbrido reúne vantagens complementares:

- A QD evita a convergência prematura ao manter a diversidade de comportamentos
- O NEAT fornece as mutações estruturais necessárias para descobrir redes complexas
- A seleção desacoplada permite ajustar de forma independente a exploração e o aproveitamento das soluções encontradas

Nos experimentos, a redução linear do peso (de 0.7 a 0.3) superou tanto os pesos fixos quanto o decaimento exponencial.

### 5.1.4 Limitações

**Especificidade do domínio**: validei os resultados em um único domínio de controle. Ainda é preciso investigar se eles se generalizam para classes mais amplas de tarefas.

**Gargalo na física**: a simulação de física consome 57.7% do tempo de cada avaliação e limita a taxa de avaliações. Acelerar a física com a GPU (por exemplo, com Warp ou PhysX) poderia trazer um ganho adicional de 3-5x.

**Limites de memória**: acima de 4,800, aumentar o tamanho do lote traz ganhos cada vez menores por causa da largura de banda da memória. Distribuir o trabalho entre várias GPUs poderia resolver o problema.

**Custo do NEAT**: as operações de mutação da topologia continuam sequenciais. Paralelizar a especiação e o alinhamento para o cruzamento ainda é um desafio em aberto.

## 5.2 Resumo das contribuições

Neste artigo, apresentei o VIVA-QD com as seguintes contribuições:

1. **Nova arquitetura**: um pipeline de quatro camadas em Gleam, Erlang, Rust e CUDA que combina as vantagens da programação funcional com o desempenho da GPU e chega a 320,000 avaliações por segundo.

2. **HoloMAP-Elites**: extensão do MAP-Elites que usa representações holográficas reduzidas para codificar genomas e extrair comportamentos, com operações aceleradas pela cuFFT.

3. **Híbrido QD-NEAT**: mecanismo de seleção desacoplado que reduz o peso de forma linear para equilibrar a manutenção da diversidade e a otimização do fitness.

4. **Validação empírica**: demonstração de uma aceleração de 50,000x em relação às implementações sequenciais de referência, de 57.9% de cobertura do MAP-Elites e de uma tolerância robusta a falhas graças à supervisão do OTP.

5. **Implementação aberta**: código-fonte completo disponível em github.com/gabrielmaialva33/viva para que outros possam reproduzir e ampliar o trabalho.

## 5.3 Trabalhos futuros

### 5.3.1 Extensões de curto prazo

- **Física na GPU**: integrar o Warp ou o PhysX para simular a física em paralelo
- **Várias GPUs**: distribuir o arquivo entre GPUs para trabalhar com espaços de comportamentos maiores
- **Transferência entre domínios**: validar o método em robótica (MuJoCo) e jogos (Atari)

### 5.3.2 Linhas de pesquisa

- **Resolução adaptativa da grade**: CVT-MAP-Elites dinâmico com tesselação baseada em HRR
- **Meta-aprendizado**: aprender as projeções dos descritores de comportamento a partir da estrutura da tarefa
- **Evolução contínua**: aprendizado ao longo da vida com poda e expansão do arquivo
- **QD distribuída**: MAP-Elites federado entre várias máquinas

### 5.3.3 Integração com a VIVA

O VIVA-QD é a base da evolução das redes neurais no projeto mais amplo da VIVA, que investiga a consciência emergente por meio de:

- **Arquitetura da alma**: redes neurais que evoluíram por QD e atuam como módulos cognitivos
- **Memória holográfica**: memória episódica baseada em HRR com associação emocional
- **Cognição corporificada**: integração dos sensores para que a evolução leve em conta o hardware

## 5.4 Conclusão

O VIVA-QD mostra que a neuroevolução por qualidade e diversidade pode alcançar um desempenho viável na prática com uma arquitetura heterogênea. Ao aproveitar os pontos fortes de cada tecnologia — a segurança de tipos do Gleam, a tolerância a falhas do Erlang, a segurança de memória do Rust e o paralelismo do CUDA —, consegui uma taxa de avaliações competitiva com a de frameworks especializados sem perder a flexibilidade da evolução de topologias do NEAT.

Com a aceleração de 50,000x, experimentos de QD que levavam uma semana passam a levar minutos por iteração, o que democratiza o acesso à computação evolutiva em larga escala. Com a codificação de genomas por HRR, o VIVA-QD oferece uma base para investigar a relação entre neuroevolução, representações distribuídas e comportamento emergente em domínios complexos.

Acredito que este trabalho abre novas linhas de pesquisa na interseção da programação funcional com a computação evolutiva. Ele mostra que os pontos fortes do ecossistema da BEAM, a confiabilidade e a concorrência, podem complementar a aceleração por GPU em vez de competir com ela.

---

## Agradecimentos

Fiz esta pesquisa no GATO-PC, em Capão Bonito, Brasil. Agradeço às comunidades de Gleam e Erlang pela excelente documentação e à equipe do burn-rs pela agilidade na resolução de problemas.

## Referências

1. Cully, A., Clune, J., Tarapore, D., & Mouret, J. B. (2015). Robots that can adapt like animals. Nature, 521(7553), 503-507.

2. Eliasmith, C. (2013). How to build a brain: A neural architecture for biological cognition. Oxford University Press.

3. Fontaine, M. C., Togelius, J., Nikolaidis, S., & Hoover, A. K. (2020). Covariance matrix adaptation for the rapid illumination of behavior space. Proceedings of the 2020 Genetic and Evolutionary Computation Conference, 94-102.

4. Fontaine, M. C., & Nikolaidis, S. (2021). Differentiable quality diversity. Advances in Neural Information Processing Systems.

5. Gayler, R. W. (2003). Vector symbolic architectures answer Jackendoff's challenges for cognitive neuroscience. arXiv preprint cs/0412059.

6. Gravina, D., Khalifa, A., Liapis, A., Togelius, J., & Yannakakis, G. N. (2019). Procedural content generation through quality diversity. 2019 IEEE Conference on Games (CoG), 1-8.

7. Lehman, J., & Stanley, K. O. (2011). Abandoning objectives: Evolution through the search for novelty alone. Evolutionary computation, 19(2), 189-223.

8. Mouret, J. B., & Clune, J. (2015). Illuminating search spaces by mapping elites. arXiv preprint arXiv:1504.04909.

9. Plate, T. A. (1995). Holographic reduced representations. IEEE Transactions on Neural networks, 6(3), 623-641.

10. Rachkovskij, D. A. (2001). Representation and processing of structures with binary sparse distributed codes. IEEE Transactions on Knowledge and Data Engineering, 13(2), 261-276.

11. Stanley, K. O., & Miikkulainen, R. (2002). Evolving neural networks through augmenting topologies. Evolutionary computation, 10(2), 99-127.

12. Stanley, K. O., D'Ambrosio, D. B., & Gauci, J. (2009). A hypercube-based encoding for evolving large-scale neural networks. Artificial life, 15(2), 185-212.

13. Tang, Y., Tian, Y., & Ha, D. (2022). EvoJAX: Hardware-accelerated neuroevolution. arXiv preprint arXiv:2202.05008.

14. Vassiliades, V., Chatzilygeroudis, K., & Mouret, J. B. (2018). Using centroidal voronoi tessellations to scale up the multidimensional archive of phenotypic elites algorithm. IEEE Transactions on Evolutionary Computation.

15. Wang, H., Rahnamayan, S., & Wu, Z. (2013). Parallel differential evolution with self-adapting control parameters and generalized opposition-based learning for solving high-dimensional optimization problems. Journal of Parallel and Distributed Computing, 73(1), 62-73.
