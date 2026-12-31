# VIVA-QD: neuroevolução por qualidade e diversidade em Gleam

[![Licença: GPLv3](https://img.shields.io/badge/License-GPLv3-yellow.svg)](../../../../../LICENSE)
[![Gleam](https://img.shields.io/badge/Gleam-1.20-pink)](https://gleam.run)

O VIVA-QD evolui pequenas redes neurais que jogam uma sinuca simplificada e guarda a melhor para cada tipo de comportamento. A busca é escrita em Gleam e roda na máquina virtual do Erlang; a física roda em código nativo.

> **Correção, dezembro de 2026.** Versões anteriores desta página afirmavam 320,000 avaliações por segundo em uma GPU, uma aceleração de 50,000x e um artigo na GECCO 2025. Não encontrei registro das medições nem de um artigo aceito. Os resultados abaixo foram executados de novo a partir do histórico do git. A [lista de afirmações retiradas](paper/experiments.md#45-afirmações-retiradas) explica o que havia de errado em cada uma.

---

## Resultados

| | Treinador com NEAT (QD v6) | Treinador de rede fixa (QD v10) | Busca aleatória |
|---|---|---|---|
| Gerações | 100 | 300 | 301 lotes de 100 |
| Sementes | 1 | 10 | 10 |
| Cobertura da grade de 10 x 10 | 57% | 56.9% ± 4.0 | **80.0% ± 1.5** |
| Melhor fitness | 80.0 | 59.5 ± 10.6 | **71.6 ± 5.6** |
| QD-Score | 2,611 | 874 ± 67 | **2,537 ± 81** |

O treinador com NEAT usa outra física e outra função de fitness, então compare só as duas últimas colunas. A busca aleatória usa a mesma rede e não mais episódios do que o treinador de rede fixa, e se sai melhor.

A chamada nativa avalia de 31,000 a 69,000 episódios por segundo no processador, conforme o tamanho do lote. Não relato nenhum resultado de GPU.

---

## O que há no repositório

- **O artigo**: [resumo](paper/abstract.md), [introdução](paper/introduction.md), [trabalhos relacionados](paper/related_work.md), [metodologia](paper/methodology.md), [experimentos](paper/experiments.md) e [conclusão](paper/conclusion.md)
- **A nova execução**: um [script](../../../../research/viva-qd/reproduce/run.sh), as [alterações nos treinadores antigos](../../../../research/viva-qd/reproduce/patch.py) e os números brutos ([rede fixa](../../../../research/viva-qd/reproduce/fixed_net.csv), [NEAT](../../../../research/viva-qd/reproduce/neat.csv), [velocidade](../../../../research/viva-qd/reproduce/throughput.csv))
- **O código**: `src/viva/neural/neat.gleam` (NEAT), `src/viva/neural/holomap.gleam` (grade holográfica), `src/viva/neural/glands.gleam` (convolução na GPU) e `native/viva_burn` (física em lote)
- **Documentação técnica**: [arquitetura, API e desempenho](../../architecture/viva-qd/README.md)

Os dois treinadores saíram da branch principal em 2026. O script os busca no histórico do git.

---

## Como rodar de novo

Você precisa de Gleam, Erlang/OTP, Rust, Python 3 e, para o `make burn`, do CUDA Toolkit. A avaliação em si roda no processador.

```bash
git clone https://github.com/gabrielmaialva33/viva.git
cd viva
make burn jolt
docs/research/viva-qd/reproduce/run.sh fixed        # about a minute
docs/research/viva-qd/reproduce/run.sh throughput   # about a minute
docs/research/viva-qd/reproduce/run.sh neat         # about 15 minutes
```

---

## Como citar

O artigo é um rascunho não publicado. Se usar o código, cite o repositório:

```bibtex
@misc{maia2026vivaqd,
  title        = {{VIVA-QD}: Quality-Diversity Neuroevolution on {Erlang/OTP},
                  Measured Again},
  author       = {Maia, Gabriel},
  year         = {2026},
  howpublished = {\url{https://github.com/gabrielmaialva33/viva}},
  note         = {Unpublished draft}
}
```

---

## Licença

Este projeto é licenciado sob a GNU General Public License, versão 3 (`GPL-3.0-only`). Veja os detalhes em [LICENSE](../../../../../LICENSE).

---

## Contato

**Gabriel Maia**
- GitHub: [@gabrielmaialva33](https://github.com/gabrielmaialva33)
- Local: Capão Bonito, SP, Brasil

Se tiver dúvidas sobre o artigo ou o código, abra uma issue no GitHub.
