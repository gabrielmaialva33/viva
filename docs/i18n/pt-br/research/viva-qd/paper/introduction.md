# 1. Introdução

## 1.1 Motivação

A neuroevolução procura redes neurais por variação e seleção, em vez de descida de gradiente. Quando a seleção olha só para o fitness, a busca costuma se fixar em um único tipo de solução. Os algoritmos de qualidade e diversidade (QD) guardam muitos tipos. O MAP-Elites (Mouret & Clune, 2015), o mais conhecido deles, divide o espaço de comportamentos em células e guarda a solução de maior fitness encontrada em cada uma.

QD precisa de muitas avaliações, e por isso a maioria dos sistemas recentes roda em GPU com redes de formato fixo. O VIVA-QD faz outra pergunta: até onde vai uma busca QD com a lógica escrita em Gleam, na máquina virtual do Erlang, e só a física em código nativo?

## 1.2 Contribuições

1. **Dois treinadores em Gleam**: um evolui a topologia da rede com o NEAT e simula com o Jolt Physics; o outro usa uma rede fixa e avalia a população inteira em uma única chamada nativa.
2. **Uma nova execução a partir do histórico do git**: um script restaura cada treinador no commit original e imprime os números brutos. Os arquivos CSV são publicados junto com o artigo.
3. **Um resultado negativo**: no treinador de rede fixa, o passo de gradiente não teve efeito sobre a cobertura nem sobre o melhor fitness, e um erro nas sementes deixou a busca aleatória pior do que uma busca simples.
4. **Uma correção**: as afirmações da versão anterior que não têm uma execução por trás estão listadas e retiradas na seção 4.5.

## 1.3 Domínio do problema

A tarefa é uma sinuca simplificada com oito bolas. A rede vê a mesa e escolhe uma tacada; um episódio tem três tacadas. A tarefa exige:

- **Geometria**: achar o ângulo que leva uma bola à caçapa
- **Planejamento**: deixar a bola branca em um bom lugar para a próxima tacada
- **Controle contínuo**: três saídas (ângulo, força e efeito lateral)

## 1.4 Organização do artigo

A seção 2 examina trabalhos relacionados. A seção 3 descreve os dois treinadores. A seção 4 apresenta as medições e as correções. A seção 5 discute os resultados.
