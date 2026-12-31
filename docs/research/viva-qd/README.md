# VIVA-QD: Quality-Diversity Neuroevolution in Gleam

[![License: GPLv3](https://img.shields.io/badge/License-GPLv3-yellow.svg)](../../../LICENSE)
[![Gleam](https://img.shields.io/badge/Gleam-1.20-pink)](https://gleam.run)

VIVA-QD evolves small neural networks that play a billiards task and keeps the best one for each kind of behavior. The search is written in Gleam and runs on the Erlang virtual machine; the physics runs in native code.

> **Correction, December 2026.** Earlier versions of this page claimed 320,000 evaluations per second on a GPU, a 50,000x speedup and a paper at GECCO 2025. We found no record of the measurements or of an accepted paper. The results below were run again from the git history. The [list of withdrawn claims](paper/experiments.md#45-withdrawn-claims) says what was wrong with each one.

---

## Results

| | NEAT trainer (QD v6) | Fixed-network trainer (QD v10) | Random search |
|---|---|---|---|
| Generations | 100 | 300 | 301 batches of 100 |
| Seeds | 1 | 10 | 10 |
| Coverage of the 10 x 10 grid | 57% | 56.9% ± 4.0 | **80.0% ± 1.5** |
| Best fitness | 80.0 | 59.5 ± 10.6 | **71.6 ± 5.6** |
| QD-Score | 2,611 | 874 ± 67 | **2,537 ± 81** |

The NEAT trainer uses other physics and another fitness function, so compare only the last two columns. Random search uses the same network and no more episodes than the fixed-network trainer, and it does better.

The native call evaluates 31,000 to 69,000 episodes per second on the CPU, depending on the batch size. No GPU result is reported.

---

## What Is in the Repository

- **The paper**: [abstract](paper/abstract.md), [introduction](paper/introduction.md), [related work](paper/related_work.md), [methodology](paper/methodology.md), [experiments](paper/experiments.md) and [conclusion](paper/conclusion.md)
- **The rerun**: a [script](reproduce/run.sh), the [changes to the old trainers](reproduce/patch.py) and the raw numbers ([fixed network](reproduce/fixed_net.csv), [NEAT](reproduce/neat.csv), [throughput](reproduce/throughput.csv))
- **The code**: `src/viva/neural/neat.gleam` (NEAT), `src/viva/neural/holomap.gleam` (holographic grid), `src/viva/neural/glands.gleam` (GPU convolution) and `native/viva_burn` (batched physics)
- **Technical documentation**: [architecture, API and performance](../../architecture/viva-qd/README.md)

The two trainers left the main branch in 2026. The script takes them from the git history.

---

## Run It Again

You need Gleam, Erlang/OTP, Rust, Python 3 and, for `make burn`, a CUDA toolkit. The evaluation itself runs on the CPU.

```bash
git clone https://github.com/gabrielmaialva33/viva.git
cd viva
make burn jolt
docs/research/viva-qd/reproduce/run.sh fixed        # about a minute
docs/research/viva-qd/reproduce/run.sh throughput   # about a minute
docs/research/viva-qd/reproduce/run.sh neat         # about 15 minutes
```

---

## Citation

The paper is an unpublished draft. If you use the code, please cite the repository:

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

## License

This project is licensed under the GNU General Public License v3 (`GPL-3.0-only`). See [LICENSE](../../../LICENSE) for details.

---

## Contact

**Gabriel Maia**
- GitHub: [@gabrielmaialva33](https://github.com/gabrielmaialva33)
- Location: Capao Bonito, SP, Brazil

For questions about the paper or the code, please open an issue on GitHub.
