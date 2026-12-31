# Documentação do artigo sobre o VIVA-QD

Esta pasta contém a estrutura do artigo científico para submissão à GECCO 2025.

## Estrutura do artigo

| Arquivo | Seção | Número de palavras (meta) |
|------|---------|---------------------|
| [abstract.md](abstract.md) | Resumo | 250 palavras |
| [introduction.md](introduction.md) | 1. Introdução | 800 palavras |
| [related_work.md](related_work.md) | 2. Trabalhos relacionados | 1000 palavras |
| [methodology.md](methodology.md) | 3. Metodologia | 1500 palavras |
| [experiments.md](experiments.md) | 4. Experimentos | 1200 palavras |
| [conclusion.md](conclusion.md) | 5. Discussão e conclusão | 800 palavras |

**Meta total: ~5,500 palavras** (limite da GECCO para artigos completos: 8 páginas)

## Compilação

Para compilar as seções em um único documento LaTeX:

```bash
# Using pandoc
pandoc abstract.md introduction.md related_work.md methodology.md \
       experiments.md conclusion.md \
       -o viva_qd_gecco2025.tex \
       --template=acmart.tex \
       --bibliography=references.bib

# Or directly to PDF
pandoc *.md -o viva_qd_gecco2025.pdf \
       --template=acmart.tex \
       --citeproc
```

## Principais métricas a citar

| Métrica | Valor | Fonte |
|--------|-------|--------|
| Peak throughput | 320,000 avaliações/s | `experiments.md`, seção 4.2.1 |
| Speedup | 50,000x | `experiments.md`, seção 4.2.2 |
| MAP-Elites coverage | 57.9% | `experiments.md`, seção 4.3.1 |
| QD-Score | 908.3 | `experiments.md`, seção 4.3.2 |
| Parallel simulations | 4,800 | `methodology.md`, seção 3.4 |

## Figuras a incluir

- [ ] Diagrama da arquitetura do sistema
- [ ] Fluxograma do algoritmo HoloMAP-Elites
- [ ] Gráfico da taxa de avaliações em função do tamanho do lote
- [ ] Progresso do treino (fitness ao longo das gerações)
- [ ] Mapa de calor do MAP-Elites
- [ ] Gráfico comparativo do estudo de ablação

## Conferência prevista

**GECCO 2025** - Genetic and Evolutionary Computation Conference
- Prazo de submissão: a definir (geralmente em fevereiro)
- Conferência: julho de 2025, em Melbourne, Austrália
- Trilha: neuroevolução / qualidade e diversidade

## Autores

Gabriel Maia
Pesquisador independente
Capão Bonito, SP, Brasil

## Contato

Para colaborar ou tirar dúvidas sobre o artigo:
- Issues no GitHub: https://github.com/gabrielmaialva33/viva/issues
