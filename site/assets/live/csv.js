// From raw results to the lines of each experiment's CSV. `lab` is site/live/src/viva_lab.gleam; it does the
// statistics, so the only thing decided here is the order of the runs, which changes the last digit of a sum.

const pairs = (lab, metrics) => lab.list(metrics.map(([name, value]) => [name, value]));

/** The conditions of one seed, in the order in which the command line adds them. */
function ordered(lab, conditions) {
  return lab
    .order(lab.list(conditions))
    .toArray()
    .map((modules) => [modules, conditions.indexOf(modules)]);
}

export function healing(lab, results) {
  const order = ordered(lab, [0, 1, 2].map(lab.healing_modules));
  const lines = ["world,condition,metric,mean,standard_error"];
  for (let world = 0; world < 4; world++) {
    const runs = [];
    for (let seed = 0; seed < 40; seed++)
      for (const [modules, i] of order)
        runs.push(lab.run(201 + seed, modules, pairs(lab, results[(world * 40 + seed) * 3 + i])));
    lines.push(...lab.healing_csv(world, lab.list(runs)).toArray());
  }
  return lines;
}

export function modules(lab, results) {
  const order = ordered(
    lab,
    Array.from({ length: 17 }, (_, i) => lab.modules_of(i)),
  );
  const runs = [];
  for (let seed = 0; seed < 20; seed++)
    for (const [modules, i] of order) runs.push(lab.run(1 + seed, modules, pairs(lab, results[seed * 17 + i])));
  return lab.modules_csv(lab.list(runs)).toArray();
}

export function lives(lab, results) {
  const healed = lab.healing_modules(1);
  const runs = results.flatMap((arms, i) =>
    arms.map(([arm, metrics]) => [arm, lab.run(301 + i, healed, pairs(lab, metrics))]),
  );
  return lab.lives_csv(lab.list(runs)).toArray();
}
