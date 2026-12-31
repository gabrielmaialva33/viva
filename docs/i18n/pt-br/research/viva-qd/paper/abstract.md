# Resumo

**VIVA-QD: neuroevolução por qualidade e diversidade em Erlang/OTP, medida de novo**

O VIVA-QD evolui pequenas redes neurais que jogam uma versão simplificada de sinuca. Ele guarda a melhor rede para cada tipo de comportamento em uma grade MAP-Elites. A busca é escrita em Gleam e roda na máquina virtual do Erlang; a física roda em bibliotecas nativas. Neste artigo, rodo de novo duas versões arquivadas do treinador, tiradas do histórico do git, e relato só o que essas execuções mostram.

O primeiro treinador evolui a topologia da rede com o NEAT. Em uma execução de 100 gerações, ele preencheu 57 das 100 células, com melhor fitness de 80.0 e QD-Score de 2,611. O segundo usa uma rede fixa e simula a população inteira em uma única chamada nativa. Em dez sementes, ele preencheu 56.9 ± 4.0 células. Tirar o passo de gradiente não mudou a cobertura nem o melhor fitness em nenhuma semente. A busca aleatória dele também se repetia: um erro nas sementes deixou no máximo 1,595 redes aleatórias distintas em uma execução inteira. Com redes distintas e o mesmo orçamento, a busca aleatória simples preencheu 80.0 ± 1.5 células.

A chamada nativa avalia de 31,000 a 69,000 episódios por segundo no processador, conforme o tamanho do lote. Uma versão anterior deste artigo afirmava 320,000 avaliações por segundo em uma GPU e uma aceleração de 50,000x. Nada no repositório sustenta essas afirmações, e elas foram retiradas.

**Palavras-chave:** qualidade e diversidade, NEAT, neuroevolução, MAP-Elites, reprodutibilidade, programação funcional, Erlang, Gleam
