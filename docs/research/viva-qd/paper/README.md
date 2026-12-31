# VIVA-QD Paper

This directory has the sections of an unpublished draft. It was rewritten in December 2026 with measurements that can be run again; [Section 4.5](experiments.md#45-withdrawn-claims) lists what was withdrawn.

## Sections

| File | Section |
|------|---------|
| [abstract.md](abstract.md) | Abstract |
| [introduction.md](introduction.md) | 1. Introduction |
| [related_work.md](related_work.md) | 2. Related Work |
| [methodology.md](methodology.md) | 3. Methodology |
| [experiments.md](experiments.md) | 4. Experiments |
| [conclusion.md](conclusion.md) | 5. Discussion and Conclusion |

## Where Each Number Comes From

| Number | Section | Data |
|--------|---------|------|
| Fixed network, NES and random search | 4.2 | [fixed_net.csv](../reproduce/fixed_net.csv) |
| NEAT | 4.3 | [neat.csv](../reproduce/neat.csv) |
| Episodes per second | 4.4 | [throughput.csv](../reproduce/throughput.csv) |

[run.sh](../reproduce/run.sh) produces the three files.

## Build a PDF

```bash
pandoc abstract.md introduction.md related_work.md methodology.md \
       experiments.md conclusion.md -o viva_qd.pdf
```

## Before Submitting

- Run the NEAT trainer with several seeds and a random baseline
- Compare the CUDA kernels with the CPU physics before reporting any GPU number
- Add figures from the CSV files

## Author

Gabriel Maia
Independent Researcher
Capao Bonito, SP, Brazil

Questions about the paper: https://github.com/gabrielmaialva33/viva/issues
