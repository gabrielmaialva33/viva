# Resumo

**VIVA-QD: um framework híbrido de neuroevolução por qualidade e diversidade com avaliação acelerada por GPU em Erlang/OTP**

Apresento o VIVA-QD, um novo framework de neuroevolução que combina algoritmos de qualidade e diversidade (QD) com a evolução de topologias do NEAT e chega a 320,000 avaliações por segundo em uma única GPU RTX 4090. O sistema traz três inovações principais: (1) um pipeline inédito de Gleam para Rust e de Rust para CUDA que liga a programação funcional ao processamento em GPU, (2) o HoloMAP-Elites, uma extensão do MAP-Elites que usa representações holográficas reduzidas (HRR) para codificar o comportamento de forma compacta, e (3) um mecanismo que separa o fitness da seleção e reduz o peso de forma linear para equilibrar a busca por novas soluções e o aproveitamento das já encontradas.

Avaliei o VIVA-QD em um domínio de referência para problemas de controle e mostrei que, em até 50 gerações, o método cobre 57.9% da grade do MAP-Elites e alcança um QD-Score de 908.3. Com a integração que desenvolvi para o Jolt Physics, o framework processa 4,800 simulações de física em paralelo e atinge uma aceleração de 50,000x em relação à avaliação sequencial em CPU.

Na implementação, uso a BEAM, máquina virtual do Erlang, para a supervisão tolerante a falhas. As operações que exigem mais processamento ficam a cargo de funções nativas em Rust (NIFs), que usam a cuFFT para a convolução circular das HRR e o burn-rs para a inferência em lote das redes neurais. Essa arquitetura viabiliza a primeira aplicação prática da neuroevolução por qualidade e diversidade em sistemas funcionais baseados em atores e abre novas linhas de pesquisa em sistemas evolutivos robustos que se recuperam sozinhos de falhas.

**Palavras-chave:** qualidade e diversidade, NEAT, neuroevolução, MAP-Elites, aceleração por GPU, programação funcional, Erlang, Gleam, representações holográficas reduzidas
