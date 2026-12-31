"""Changes the two archived trainers just enough to run today. Usage: patch.py <fixed|neat> <trainer.gleam>"""
import sys
from pathlib import Path

which, path = sys.argv[1], Path(sys.argv[2])
source = path.read_text()


def swap(old, new, times=1):
    global source
    assert source.count(old) == times, f"{old!r}: {source.count(old)} times"
    source = source.replace(old, new)


if which == "fixed":
    # list.range left the standard library.
    source = source.replace("list.range(", "range.range_inclusive(")
    swap("import viva/lifecycle/burn\n", "import viva/lifecycle/burn\nimport viva/utils/range\n")
    # The seed and the distance between the seeds of two generations become parameters.
    swap("train(generations: Int, config: QDConfig)", "train(generations: Int, config: QDConfig, seed: Int)")
    swap("exploration_phase(archive, config, 0, 42)", "exploration_phase(archive, config, 0, seed)")
    swap("train_loop(archive, generations, 0, config, 42)", "train_loop(archive, generations, 0, config, seed)")
    swap("train(300, config)", "train(300, config, 42)")
    swap("seed + generation * 5000)", "seed + generation * config.seed_stride)")
    swap("    log_interval: Int,\n", "    log_interval: Int,\n    seed_stride: Int,\n")
    swap("    log_interval: 5,\n", "    log_interval: 5,\n    seed_stride: 5000,\n")
    source += '''
pub fn random_population(count: Int, weights: Int, seed: Int) -> List(List(Float)) {
  generate_random_population(count, weights, seed)
}

/// Episodes evaluated, counting every NES step in full: 16 perturbations and the updated weights, for 10 elites.
pub fn evaluations(generations: Int, config: QDConfig, seed: Int) -> Int {
  range.range_inclusive(0, generations - 1)
  |> list.fold(config.population_size, fn(total, generation) {
    case pseudo_random(seed + generation) <. config.gradient_phase_ratio {
      True -> total + config.elites_per_generation * { config.num_perturbations + 1 }
      False -> total + config.population_size
    }
  })
}
'''
else:
    # The GPU check is only a line of text, and loads a library the trainer does not use.
    swap("import viva/glands\n", "")
    swap('io.println("GPU Status: " <> glands.check())', "Nil")
    # Genomes are evaluated side by side; the order and the results stay the same.
    swap("let evaluated = list.map(genomes, fn(genome) {", "let evaluated = pmap(genomes, fn(genome) {")
    swap("..list.map(initial_mutants, fn(g) {", "..pmap(initial_mutants, fn(g) {")
    source += '\n@external(erlang, "par_ffi", "pmap")\nfn pmap(items: List(a), f: fn(a) -> b) -> List(b)\n'

path.write_text(source)
