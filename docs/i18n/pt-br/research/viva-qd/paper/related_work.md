# 2. Trabalhos relacionados

## 2.1 Algoritmos de qualidade e diversidade

A otimização por qualidade e diversidade (QD) muda o foco: em vez de otimizar um único objetivo, busca manter um conjunto variado de soluções de alto desempenho. A área surgiu da observação de que manter a diversidade pode melhorar tanto a exploração do espaço de busca quanto a qualidade da solução final.

A **busca por novidade** (Lehman & Stanley, 2011) mostrou que otimizar apenas a novidade do comportamento pode superar a busca por fitness em domínios enganosos. Sozinha, porém, a busca por novidade não garante soluções de alta qualidade.

O **MAP-Elites** (Mouret & Clune, 2015) discretiza o espaço de comportamentos em uma grade e guarda em cada célula a solução de maior fitness. O algoritmo já teve sucesso em robótica (Cully et al., 2015), jogos (Fontaine et al., 2020) e geração procedural de conteúdo (Gravina et al., 2019).

O **CVT-MAP-Elites** (Vassiliades et al., 2018) substitui a grade uniforme por uma tesselação centroidal de Voronoi, o que melhora a cobertura em espaços de comportamentos com muitas dimensões. Na extensão HoloMAP, uso projeções de HRR para obter ganhos semelhantes sem mudar a resolução da grade.

O **CMA-ME** (Fontaine & Nikolaidis, 2021) combina MAP-Elites e CMA-ES para otimização contínua e alcança resultados de ponta nos benchmarks de QD. O VIVA-QD aplica princípios semelhantes ao fazer atualizações por gradiente com NES dentro das células do arquivo.

## 2.2 NEAT e evolução de topologias

O **NEAT** (Stanley & Miikkulainen, 2002) revolucionou a neuroevolução ao fazer evoluir ao mesmo tempo a topologia e os pesos da rede. Entre as principais inovações estão:

- Marcas históricas (números de inovação) para alinhar os genes no cruzamento
- Especiação para proteger inovações estruturais
- Inicialização com uma rede mínima que ganha complexidade ao longo da evolução

O **HyperNEAT** (Stanley et al., 2009) estende o NEAT com uma codificação indireta por meio de redes composicionais geradoras de padrões (CPPNs), o que permite evoluir redes de grande porte com regularidades geométricas.

**NEAT-Python** e **neat-gru** são implementações bastante usadas, mas nenhuma das duas usa a GPU para acelerar as operações centrais do NEAT. Neste trabalho, mantenho a evolução de topologias do NEAT e acelero a avaliação de fitness.

## 2.3 Neuroevolução acelerada por GPU

O **EvoJAX** (Tang et al., 2022) implementa algoritmos de neuroevolução em JAX e consegue ganhos expressivos de velocidade com operações vetorizadas. Mas se concentra em redes de topologia fixa e não dá suporte à mutação estrutural nos moldes do NEAT.

As implementações de **PGPE-GPU** e **OpenAI-ES** mostram que métodos baseados em populações podem ganhar muito com o paralelismo da GPU quando as arquiteturas das redes são fixas.

A **evolução diferencial em GPU** (Wang et al., 2013) relata ganhos de até 75x sobre a CPU, mas otimiza vetores reais de tamanho fixo, não topologias de rede.

Este trabalho se distingue por:
1. Dar suporte a redes de topologia variável (NEAT)
2. Integrar-se à programação funcional (Erlang/Gleam)
3. Oferecer tolerância a falhas por meio da supervisão do OTP

## 2.4 Representações holográficas reduzidas

A **HRR** (Plate, 1995) usa a convolução circular para representar estruturas simbólicas de forma distribuída. Suas principais propriedades são:

- Associação: é possível associar dois vetores por convolução circular
- Dissociação: recuperação aproximada por correlação circular
- Superposição: é possível somar várias associações
- Número fixo de dimensões, independentemente da profundidade da estrutura

As HRR já foram aplicadas a:
- Raciocínio por analogia (Eliasmith, 2013)
- Memória semântica neural (Gayler, 2003)
- Arquiteturas cognitivas (Rachkovskij, 2001)

Até onde sei, o VIVA-QD é a primeira aplicação de HRR à codificação de genomas em algoritmos de qualidade e diversidade.

## 2.5 Erlang/OTP no aprendizado de máquina

O ecossistema do Erlang ainda é pouco usado no aprendizado de máquina por causa de antigas preocupações com o desempenho. Entre os avanços recentes estão:

O **Nx** (Numerical Elixir) oferece operações com tensores e compilação para CPU ou GPU sem depender de um backend específico. Mas o foco do Nx é o cálculo direto, não os algoritmos evolutivos.

O **Axon** oferece abstrações de redes neurais sobre o Nx, mas não dá suporte à neuroevolução.

O **Rustler** permite escrever NIFs em Rust com verificações automáticas de segurança. É essa a ponte entre a BEAM e o código nativo que o VIVA-QD usa.

Neste trabalho, mostro que os pontos fortes da BEAM, a tolerância a falhas e a concorrência, podem complementar a aceleração por GPU em vez de competir com ela.

## 2.6 Como o VIVA-QD se compara aos demais

| Sistema | Suporte a QD | Topologia NEAT | Aceleração por GPU | Tolerância a falhas |
|--------|-----------|---------------|-----------|----------------|
| NEAT-Python | Não | Sim | Não | Não |
| EvoJAX | Limitado | Não | Sim | Não |
| CMA-ME | Sim | Não | Só CPU | Não |
| VIVA-QD | Sim | Sim | Sim | Sim |

Graças à arquitetura heterogênea em Gleam, Rust e CUDA, o VIVA-QD é o único a reunir as quatro propriedades.
