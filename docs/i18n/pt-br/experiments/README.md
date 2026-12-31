# Experimentos

Cada experimento tem uma pasta com tudo que é dele. Os resultados negativos ficam no relatório.

| Experimento | Data | Critérios definidos antes da rodada |
|---|---|---|
| [Ablação de módulos](module-ablation/report.md) | 2026-12-31 | [não](module-ablation/prereg.md) |
| [Cura](healing/report.md) | 2026-12-31 | [sim](healing/prereg.md) |
| [Renascimento](rebirth/report.md) | 2026-12-31 | [sim](rebirth/prereg.md) |
| [Herança](inheritance/report.md) | 2026-12-31 | [sim](inheritance/prereg.md) |

Cada pasta tem:

- `prereg.md`: os critérios e quando foram definidos. Se não houve critérios, o arquivo diz isso.
- `report.md`: data, desenho do experimento, resultados e limites.
- `run.sh`: o comando exato. Imprime o CSV em stdout e não sobrescreve nada.
- O CSV bruto que o relatório descreve.

Para conferir um resultado, na raiz do repositório:

```bash
experiments/healing/run.sh | diff - experiments/healing/healing.csv
```

Num experimento novo, faça o commit de `prereg.md` antes da rodada confirmatória, para que o git comprove a ordem.
