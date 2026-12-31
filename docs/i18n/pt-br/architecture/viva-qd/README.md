# Documentação técnica do VIVA-QD

Esta pasta reúne a documentação técnica de referência da implementação do VIVA-QD.

## Conteúdo

| Documento | Descrição |
|----------|-------------|
| [architecture.md](architecture.md) | Arquitetura do sistema, fluxo de dados e detalhes dos componentes |
| [api_reference.md](api_reference.md) | Documentação completa da API de todos os módulos |
| [performance_guide.md](performance_guide.md) | Otimização, ajustes e benchmarks |

## Atalhos

### Arquitetura

- [Diagrama do sistema](architecture.md#diagrama-do-sistema)
- [Camada de aplicação em Gleam](architecture.md#1-camada-de-aplicação-em-gleam)
- [Interface das NIFs em Rust](architecture.md#31-interface-das-nifs-nativeviva_glandssrclibrs)
- [Camada de processamento em CUDA](architecture.md#4-camada-de-processamento-em-cuda)
- [Fluxo de dados](architecture.md#fluxo-de-dados)

### Referência da API

- [viva/neural/neat](api_reference.md#vivaneuralneat) - Neuroevolução com NEAT
- [viva/neural/holomap](api_reference.md#vivaneuralholomap) - MAP-Elites
- [viva/neural/glands](api_reference.md#vivaneuralglands) - Operações de HRR na GPU
- [viva/lifecycle/burn_physics](https://github.com/gabrielmaialva33/viva/blob/master/src/viva/lifecycle/burn_physics.gleam) - Funções auxiliares de física da versão antiga

### Desempenho

- [Otimização do tamanho do lote](performance_guide.md#otimização-do-tamanho-do-lote)
- [Estratégias de paralelização](performance_guide.md#estratégias-de-paralelização)
- [Otimização do uso de memória](performance_guide.md#otimização-do-uso-de-memória)
- [Problemas comuns](performance_guide.md#problemas-comuns-de-desempenho)

## Onde buscar ajuda

1. Consulte a [referência da API](api_reference.md) para conferir as assinaturas das funções
2. Leia sobre a [arquitetura](architecture.md) para entender o sistema
3. Veja o [guia de desempenho](performance_guide.md) para saber como otimizar o sistema
4. Abra uma issue no GitHub para relatar bugs ou tirar dúvidas

## Como contribuir

Ao acrescentar documentação:

1. Siga o formato e o estilo dos documentos existentes
2. Inclua exemplos de código quando fizer sentido
3. Atualize este README com as novas entradas
4. Confira se todos os links são relativos e funcionam
