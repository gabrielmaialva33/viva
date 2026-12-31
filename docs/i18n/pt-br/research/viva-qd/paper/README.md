# Artigo sobre o VIVA-QD

Esta pasta tem as seções de um rascunho não publicado. Ele foi reescrito em dezembro de 2026 com medições que podem ser repetidas; a [seção 4.5](experiments.md#45-afirmações-retiradas) lista o que foi retirado.

## Seções

| Arquivo | Seção |
|------|---------|
| [abstract.md](abstract.md) | Resumo |
| [introduction.md](introduction.md) | 1. Introdução |
| [related_work.md](related_work.md) | 2. Trabalhos relacionados |
| [methodology.md](methodology.md) | 3. Metodologia |
| [experiments.md](experiments.md) | 4. Experimentos |
| [conclusion.md](conclusion.md) | 5. Discussão e conclusão |

## De onde vem cada número

| Número | Seção | Dados |
|--------|---------|------|
| Rede fixa, NES e busca aleatória | 4.2 | [fixed_net.csv](../../../../../research/viva-qd/reproduce/fixed_net.csv) |
| NEAT | 4.3 | [neat.csv](../../../../../research/viva-qd/reproduce/neat.csv) |
| Episódios por segundo | 4.4 | [throughput.csv](../../../../../research/viva-qd/reproduce/throughput.csv) |

O [run.sh](../../../../../research/viva-qd/reproduce/run.sh) gera os três arquivos.

## Como gerar um PDF

```bash
pandoc abstract.md introduction.md related_work.md methodology.md \
       experiments.md conclusion.md -o viva_qd.pdf
```

## Antes de submeter

- Rodar o treinador com NEAT em várias sementes, com uma busca aleatória como linha de base
- Comparar os kernels CUDA com a física do processador antes de relatar qualquer número de GPU
- Incluir figuras feitas a partir dos arquivos CSV

## Autor

Gabriel Maia
Pesquisador independente
Capão Bonito, SP, Brasil

Dúvidas sobre o artigo: https://github.com/gabrielmaialva33/viva/issues
