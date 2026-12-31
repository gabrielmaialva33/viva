# 1. Introdução

## 1.1 Motivação

A neuroevolução tem dado ótimos resultados na evolução de topologias e pesos de redes neurais para tarefas complexas de controle. Mas os métodos evolutivos tradicionais enfrentam dois problemas fundamentais: (1) gargalos de processamento que limitam o número de avaliações por segundo e (2) convergência prematura para ótimos locais quando a pressão de seleção depende apenas do fitness.

Os algoritmos de qualidade e diversidade (QD) atacam o segundo problema ao manter arquivos de soluções de alto desempenho que variam ao longo das dimensões do comportamento. O MAP-Elites (Mouret & Clune, 2015) se tornou o algoritmo de QD mais usado, mas o custo computacional de avaliar milhares de soluções por geração limita seu uso na prática.

Os avanços recentes na computação em GPU aceleraram muito o aprendizado profundo, mas a neuroevolução ainda não aproveitou todo esse ganho. O principal obstáculo é a natureza sequencial da maioria dos algoritmos de neuroevolução: é difícil paralelizar com eficiência a mutação da topologia, a especiação e o cruzamento.

Apresento o VIVA-QD, um framework que supera essas limitações com uma nova arquitetura: a BEAM, máquina virtual do Erlang, cuida da orquestração e da tolerância a falhas, enquanto as NIFs em Rust com aceleração por GPU cuidam da avaliação, que exige muito processamento.

## 1.2 Contribuições

As contribuições deste artigo são:

1. **Pipeline Gleam-Erlang-Rust-CUDA**: proponho uma arquitetura de quatro camadas que combina:
   - Gleam (linguagem com tipagem estática que roda na VM do Erlang) para implementar os algoritmos com segurança de tipos
   - Erlang OTP para supervisão tolerante a falhas e paralelismo baseado em atores
   - NIFs em Rust para transferência de dados sem cópia e segurança de memória
   - Kernels CUDA para avaliar redes neurais e executar operações de HRR em paralelo

2. **HoloMAP-Elites**: uma extensão do MAP-Elites que usa representações holográficas reduzidas (Plate, 1995) para:
   - Codificar genomas de forma compacta no espaço holográfico (8192 dimensões)
   - Extrair descritores de comportamento das projeções de vetores HRR
   - Cruzar genomas por convolução circular no domínio da frequência (cuFFT)

3. **Híbrido QD-NEAT desacoplado**: um novo mecanismo de seleção que:
   - Separa a avaliação de fitness da pressão de seleção
   - Reduz o peso de forma linear (de w=0.7 a w=0.3) ao longo das gerações
   - Mantém o elitismo por célula e seleciona os pais a partir do arquivo

4. **Benchmarks de desempenho**: a avaliação empírica demonstra:
   - Taxa sustentada de 320,000 avaliações por segundo
   - Aceleração de 50,000x em relação à execução sequencial de referência
   - 4,800 simulações de física em paralelo por lote
   - 57.9% de cobertura do MAP-Elites em 50 gerações

## 1.3 Domínio do problema

Avaliei o VIVA-QD em um domínio desafiador de controle dinâmico que exige:

- **Raciocínio geométrico**: calcular os ângulos ideais da bola branca para encaçapar as bolas-alvo
- **Planejamento em várias etapas**: posicionar a bola branca para as próximas tacadas
- **Controle contínuo**: 3 saídas contínuas (ângulo, força, efeito lateral)
- **Observabilidade parcial**: informações limitadas sobre o atrito da mesa e as interações entre as bolas

O domínio oferece um espaço de comportamentos rico e métricas claras, com um custo computacional que permite fazer muitas avaliações por segundo.

## 1.4 Organização do artigo

A seção 2 examina trabalhos relacionados a algoritmos de QD, NEAT e evolução acelerada por GPU. A seção 3 detalha a metodologia, incluindo o algoritmo HoloMAP-Elites e o pipeline da GPU. A seção 4 apresenta os resultados experimentais. A seção 5 discute as implicações e limitações e encerra o artigo com direções para pesquisas futuras.
