# 5. Discussão e conclusão

## 5.1 Discussão

### 5.1.1 Uma linha de base teria mostrado o problema

O treinador de rede fixa parecia funcionar: a cobertura subia, o log alternava entre exploração e passos de gradiente, e a grade final passava da metade. Uma busca aleatória com o mesmo orçamento se sai melhor. Essa comparação leva segundos e deveria ter vindo antes de qualquer afirmação sobre o método.

### 5.1.2 Por que o NES não teve efeito

Não isolei a causa. Três detalhes do código limitam o NES: cada fase pega as dez primeiras elites da grade, não as melhores nem dez ao acaso; um passo só é aceito se o fitness sobe e o comportamento quase não muda; e a recompensa muda aos saltos, quando uma bola cai, então 16 perturbações pequenas costumam ver a mesma pontuação.

### 5.1.3 Gleam e código nativo

A divisão funcionou como forma de construir o sistema. A lógica da busca cabe em um módulo legível de Gleam, e uma única chamada nativa avalia a população inteira. O custo está na fronteira: os pesos passam por ela como listas, e mais threads quase não ajudam. Manter os pesos na memória nativa é o próximo passo a tentar.

### 5.1.4 Limitações

- Uma única tarefa, com física simplificada
- Uma única semente para o treinador com NEAT, sem linha de base
- Fitness e física diferentes nos dois treinadores, o que impede dizer qual é melhor
- Não sei quantas das 100 células podem ser alcançadas
- Nenhum resultado de GPU

## 5.2 Trabalhos futuros

- Rodar o treinador com NEAT em mais sementes, contra a busca aleatória e contra o NEAT sem a grade
- Conferir os kernels CUDA com a física do processador e só então ligá-los ao treinador
- Passar os pesos como binários ou handles nativos em vez de listas
- Testar se a codificação holográfica ajuda, com as mesmas linhas de base

## 5.3 Conclusão

O VIVA-QD mostra que dá para escrever uma busca de qualidade e diversidade em Gleam e rodá-la na máquina virtual do Erlang com física nativa. Ele não mostra que essa busca é melhor do que o acaso: a versão que pude testar com várias sementes perdeu para a busca aleatória. A versão anterior deste artigo afirmava muito mais do que os dados permitiam. O código, o script e os números brutos agora são públicos, e a próxima afirmação poderá ser conferida.

---

## Agradecimentos

Esta pesquisa foi feita no GATO-PC, em Capão Bonito, Brasil. Agradeço às comunidades do Gleam e do Erlang pela documentação e à equipe do burn-rs.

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
