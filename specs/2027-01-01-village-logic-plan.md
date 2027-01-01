# Vilarejo: plano de implementação

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** as regras do vilarejo funcionando com as almas de verdade, e uma página de texto e botões para pessoas jogarem.

**Architecture:** as regras são módulos sem tela em `site/assets/village/`, no padrão de `site/assets/game/`. Uma partida é a
semente mais as ordens: `village.js` só muda o mundo em volta das almas (lugar, maçã, próxima vida), nunca o que elas sentem. A
página em `site/village/` lê o `view` da partida e manda ordens. Ela não entra no site público.

**Tech Stack:** Gleam 1.20 (alma, compilada para JavaScript), JavaScript sem framework, Node para os testes, Biome 2.6.12,
esbuild 0.27.0, playwright-core só para o teste da página.

**Spec:** `specs/2027-01-01-village-logic.md`

Todo o código abaixo já rodou numa cópia descartável do repositório, no commit `624ab61`, tarefa por tarefa e na ordem do plano.

Depois das seis tarefas, a revisão final mudou a página, os testes e duas regras (`cast.js` e a parada `home`). Onde o código daqui
e o dos arquivos forem diferentes, valem os arquivos.

## Global Constraints

- Nenhuma ordem muda o que uma alma sente. O jogo só usa `new$`, `second`, `carry`, `feed`, `next_life`, `look` e `places`.
- Nada de `Math.random` nas regras: tudo vem de `luck(semente, assunto, …)`.
- Os números das regras ficam só em `site/assets/village/rules.js`. Mudou uma regra, sobe `VERSION`.
- Tempos no código são segundos deles: 1 segundo nosso são 5 deles. A página mostra o nosso relógio.
- Código, comentários e commits em inglês simples. Textos da página em português, sem palavra que marque gênero.
- Nada disso vai para `docs/`, que é público e exige três idiomas. A página não entra em `site/build.sh`.
- Formato: `mise exec gleam@1.20.0 -- make lint` precisa passar. O Gleam 1.17, o padrão desta máquina, formata diferente da CI.
- Não tocar em `experiments/`, nas sementes deles nem em `site/kernel`: `places` só lê, então o kernel não precisa dela.
- Trabalhar na branch `feat/village`. Nada de push sem pedido.

## Review Focus

1. **A pessoa toca duas vezes no mesmo botão.** Vale uma ordem só, e nenhum botão sai de baixo do dedo. Tarefa 6.
2. **O celular bloqueia ou a aba sai da frente no meio de um pulo.** O jogo pausa e não anda sozinho na volta. Tarefa 6.
3. **Um idoso morre no caminho ou dentro do abrigo.** A vaga abre, e o herdeiro começa em casa. Tarefa 4.
4. **A ordem é dada no último segundo antes da chuva.** Quem sai chega seco; um segundo depois, a resposta é `rain`. Tarefa 4.
5. **Um celular lento pula muito tempo.** A página continua respondendo. Tarefa 6.

## Arquivos

| Arquivo | Responsabilidade | Tarefa |
|---|---|---|
| `site/live/src/viva_live.gleam` | ganha `places`, que só lê o que a alma sabe de cada lugar | 1 |
| `site/live/bundle.sh` | junta a alma ou os experimentos num arquivo para o navegador (sai de `site/build.sh`) | 1 |
| `site/assets/village/rules.js`, `luck.js`, `sky.js` | números, sorteios e previsão | 2 |
| `site/assets/village/fear.js`, `past.js` | quanta calma falta, e o que cada um viveu antes | 3 |
| `site/assets/village/village.js` | a partida | 4 |
| `site/assets/village/story.js` | como foi cada vida | 5 |
| `site/village/` | a página: `words.js` as frases, `play.html`, `play.css`, `play.js` e `build.sh` | 6 |
| `site/test/village.mjs` | as regras, em uns 12 s | 2 a 6 |
| `site/test/village-matches.mjs` | partidas inteiras, em vários núcleos | 5 |
| `site/test/village-page.mjs` | a página num navegador | 6 |

Antes da tarefa 1:

```bash
cd ~/Projects/viva/viva
git switch -c feat/village
git add specs && git commit -m "docs(village): write the rules and the plan" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

### Task 1: A alma diz o que sabe de cada lugar

**Files:**
- Modify: `site/live/src/viva_live.gleam`, `site/build.sh`
- Create: `site/live/bundle.sh`
- Test: `site/live/test/viva_live_test.gleam`

**Interfaces:**
- Consumes: `state.safety.places` e `safety.trust`, que já existem em `src/viva/memory/safety.gleam`.
- Produces: `viva_live.places(world: World) -> List(Known)`, com `Known(place: Int, harms: Int, lived: Float, calm: Float, trust: Float)`.
  No JavaScript, `soul.places(world).toArray()` dá objetos com esses campos. `site/live/bundle.sh <soul|lab> <arquivo>`.

Hoje `look` só fala do lugar onde a alma está. O jogo precisa saber do medo de quem está em casa.

- [ ] **Step 1: Escrever o teste**

Aplicar com `git apply`:

```diff
diff --git a/site/live/test/viva_live_test.gleam b/site/live/test/viva_live_test.gleam
index d691767..5324c13 100644
--- a/site/live/test/viva_live_test.gleam
+++ b/site/live/test/viva_live_test.gleam
@@ -130,6 +130,31 @@ pub fn looking_changes_nothing_test() {
   |> should.equal(viva_live.look(live(viva_live.new(11), 600, False, False)))
 }
 
+/// The village asks about a place while she is somewhere else, and about a fear
+/// that came from the life before.
+pub fn every_place_is_read_from_anywhere_test() {
+  let there =
+    viva_live.new(3)
+    |> viva_live.carry(3)
+    |> live(40, True, True)
+    |> viva_live.hurt
+    |> live(10, True, True)
+  let view = viva_live.look(there)
+  let brambles = fn(world) {
+    list.find(viva_live.places(world), fn(known) { known.place == 3 })
+  }
+  let assert Ok(seen) = brambles(there)
+  should.equal(#(seen.harms, seen.lived, seen.calm, seen.trust), #(
+    1,
+    view.lived_here,
+    view.calm_here,
+    view.trust,
+  ))
+  let home = viva_live.carry(there, 1) |> live(30, True, True)
+  should.equal(brambles(home), Ok(seen))
+  should.equal(brambles(viva_live.next_life(home)), Ok(seen))
+}
+
 /// One whole job of the healing experiment, noise included: eight souls for an
 /// hour and the twins. These are the numbers behind experiments/healing.
 pub fn same_experiment_on_both_targets_test() {
```

- [ ] **Step 2: Ver o teste falhar**

Run: `cd site/live && gleam test --target javascript`
Expected: FAIL, não compila: o módulo `viva_live` não tem `places`.

- [ ] **Step 3: Implementar**

Aplicar com `git apply`:

```diff
diff --git a/site/live/src/viva_live.gleam b/site/live/src/viva_live.gleam
index 0fbd763..d5a3e8c 100644
--- a/site/live/src/viva_live.gleam
+++ b/site/live/src/viva_live.gleam
@@ -20,7 +20,7 @@ import viva/soul/soul.{type SoulState}
 import viva/types
 import viva_emotion
 import viva_emotion/stimulus
-import viva_glyph/glyph
+import viva_glyph/glyph.{type Glyph}
 import viva_math/random.{type Seed}
 
 /// Steps per simulated second, as in production.
@@ -104,6 +104,21 @@ pub type View {
   )
 }
 
+/// What she learned about one place, in this life and the ones before.
+pub type Known {
+  Known(
+    place: Int,
+    /// Blows she took there
+    harms: Int,
+    /// Simulated seconds spent there
+    lived: Float,
+    /// Simulated seconds spent there since the last blow there
+    calm: Float,
+    /// How much she believes that it no longer hurts (0-1)
+    trust: Float,
+  )
+}
+
 /// A first life, in the safe place that has food.
 pub fn new(seed: Int) -> World {
   let config =
@@ -234,11 +249,14 @@ pub fn carry(world: World, place: Int) -> World {
 }
 
 /// Each place has its own mark, which is how she tells them apart.
+fn mark(place: Int) -> Glyph {
+  let token = place * 60 + 10
+  glyph.new([token, token, token, token])
+}
+
 fn move_to(state: SoulState, place: Int) -> SoulState {
-  let mark = place * 60 + 10
   let food = int.to_float(place % 2)
-  let state =
-    soul.advance(state, soul.Enter(glyph.new([mark, mark, mark, mark])))
+  let state = soul.advance(state, soul.Enter(mark(place)))
   soul.SoulState(
     ..state,
     body: embodiment.apply_stimulus(state.body, embodiment.FoodSupply(food)),
@@ -370,3 +388,21 @@ pub fn look(world: World) -> View {
     },
   )
 }
+
+/// Read what she knows about every place she has been to, not only the one
+/// where she is.
+pub fn places(world: World) -> List(Known) {
+  use known <- list.filter_map(world.state.safety.places)
+  use place <- result.map(
+    list.find([0, 1, 2, 3], fn(place) {
+      glyph.equals(known.context, mark(place))
+    }),
+  )
+  Known(
+    place: place,
+    harms: known.harms,
+    lived: known.exposure,
+    calm: known.exposure -. known.exposure_at_harm,
+    trust: safety.trust(safety.Safety([known])),
+  )
+}
```

- [ ] **Step 4: Ver o teste passar nos dois alvos**

Run: `cd site/live && gleam test --target erlang && gleam test --target javascript`
Expected: `8 passed, no failures` duas vezes.

- [ ] **Step 5: Separar a montagem do pacote, com `places` na lista**

Criar `site/live/bundle.sh`:

```bash
#!/usr/bin/env bash
# Build site/live and bundle a part of it for the browser: site/live/bundle.sh <soul|lab> <output file>.
# Needs Gleam and Node (npx runs a pinned esbuild).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
js=./site/live/build/dev/javascript
case $1 in
  # The creature on the home page and the village: the real soul, compiled to JavaScript.
  soul) source="export { new\$, second, carry, feed, hurt, next_life, look, places } from \"$js/viva_live/viva_live.mjs\";" ;;
  # The experiments, for the figures inside the reports.
  lab) source="export * from \"$js/viva_live/viva_lab.mjs\"; export { toList as list } from \"$js/viva_live/gleam.mjs\";" ;;
  *) echo "site/live/bundle.sh: soul or lab, not $1" >&2 && exit 1 ;;
esac
(cd site/live && gleam build)
no_node=()
for name in fs path process crypto os url child_process buffer worker_threads; do no_node+=("--alias:node:$name=./site/live/no-node.cjs"); done
echo "$source" | npx --yes esbuild@0.27.0 --bundle --minify --format=esm --log-level=error "${no_node[@]}" --outfile="$2"
```

Aplicar com `git apply`:

```diff
diff --git a/site/build.sh b/site/build.sh
index 2b5a6a0..4b0c41b 100755
--- a/site/build.sh
+++ b/site/build.sh
@@ -4,7 +4,6 @@
 set -euo pipefail
 cd "$(dirname "${BASH_SOURCE[0]}")/.."
 out=${1:-dist}
-esbuild=esbuild@0.27.0
 
 if [[ -e $out ]]; then
   echo "site/build.sh: $out already exists, remove it first" >&2
@@ -16,15 +15,9 @@ cp site/legacy-paths.json site/404.html site/sw.js "$out/"
 cp -r site/assets docs experiments "$out/"
 cp -r build/dev/docs/viva "$out/viva"
 
-# The creature on the home page: the real soul, compiled to JavaScript.
-(cd site/live && gleam build)
-no_node=()
-for name in fs path process crypto os url child_process buffer worker_threads; do no_node+=("--alias:node:$name=./site/live/no-node.cjs"); done
-bundle() { npx --yes "$esbuild" --bundle --minify --format=esm --log-level=error "${no_node[@]}" --outfile="$out/assets/$1"; }
-js=./site/live/build/dev/javascript
-echo "export { new\$, second, carry, feed, hurt, next_life, look } from \"$js/viva_live/viva_live.mjs\";" | bundle soul.js
-# The experiments, for the figures inside the reports.
-echo "export * from \"$js/viva_live/viva_lab.mjs\"; export { toList as list } from \"$js/viva_live/gleam.mjs\";" | bundle lab.js
+# The soul and the experiments, compiled to JavaScript.
+site/live/bundle.sh soul "$out/assets/soul.js"
+site/live/bundle.sh lab "$out/assets/lab.js"
 
 # The same step in Rust: up to thousands of souls at once. site/kernel/test/parity.mjs proves it gives the same numbers.
 cargo build --quiet --release --locked --target wasm32-unknown-unknown --manifest-path site/kernel/Cargo.toml
```

- [ ] **Step 6: Conferir o pacote**

```bash
chmod +x site/live/bundle.sh
mkdir -p build && site/live/bundle.sh soul build/soul.js && site/live/bundle.sh lab build/lab.js
node -e 'import("./build/soul.js").then((soul) => console.log(Object.keys(soul).sort().join(" ")))'
```

Expected: `carry feed hurt look new$ next_life places second`.

- [ ] **Step 7: Commit**

```bash
git add site/live site/build.sh
git commit -m "feat(live): read what she knows about every place" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

### Task 2: Números, sorte e chuva

**Files:**
- Create: `site/assets/village/rules.js`, `site/assets/village/luck.js`, `site/assets/village/sky.js`
- Test: `site/test/village.mjs`

**Interfaces:**
- Consumes: `THORNS` (2) e `BRAMBLES` (3) de `site/assets/places.js`.
- Produces:
  - `rules.js`: `VERSION, LENGTH, LAST_RAIN, FAMILIES, SHELTERS, LIVES, ROAD, OLD_AGE, TIME_HERE, PEACE, BLOWS, FEAR, WALK,
    FIRST_RAIN, RAIN, DRY, HUNGRY` e as funções `fearsThorns(family)`, `isHeir(family)`, `isOld(family)`, `comesLate(family)`.
    Faixas são `[mínimo, máximo]`, com os dois incluídos.
  - `luck.js`: `luck(...subject) -> () => number` (de 0 a 1) e `between([least, most], roll) -> int`.
  - `sky.js`: `forecast(seed) -> { [place]: [from, to][] }` e `dryFor(rains, now) -> segundos` (0 se chove, `Infinity` se não
    chove mais).

- [ ] **Step 1: Escrever o teste**

Criar `site/test/village.mjs`:

```js
// The rules of the village (specs/2027-01-01-village-logic.md), with the real soul. Run after `gleam build` in site/live:
//   node site/test/village.mjs
import assert from "node:assert/strict";
import { BRAMBLES, THORNS } from "../assets/places.js";
import { luck } from "../assets/village/luck.js";
import * as rules from "../assets/village/rules.js";
import { dryFor, forecast } from "../assets/village/sky.js";

const ok = (what) => console.log(`ok  ${what}`);

// The same words give the same luck, and another subject gives another.
const draw = (...subject) => Array.from({ length: 5 }, luck(...subject));
assert.deepEqual(draw(1, "rain", 2), draw(1, "rain", 2));
assert.notDeepEqual(draw(1, "rain", 2), draw(1, "rain", 3));
assert.notDeepEqual(draw(1, "rain", 2), draw(2, "rain", 2));
ok("luck comes from the seed and the subject");

for (let seed = 1; seed <= 500; seed++) {
  const sky = forecast(seed);
  for (const place of [THORNS, BRAMBLES]) {
    let dry = 0;
    for (const [i, [from, to]] of sky[place].entries()) {
      const [least, most] = i ? rules.DRY : rules.FIRST_RAIN;
      assert(from - dry >= least && from - dry <= most, `village ${seed}: ${from - dry} s without rain`);
      assert(to - from >= rules.RAIN[0] && to - from <= rules.RAIN[1], `village ${seed}: it rains for ${to - from} s`);
      assert(to <= rules.LAST_RAIN);
      assert.equal(dryFor(sky[place], from - 1), 1);
      assert.equal(dryFor(sky[place], from), 0);
      assert.equal(dryFor(sky[place], to - 1), 0);
      assert(dryFor(sky[place], to) > 0);
      dry = to;
    }
    assert.equal(dryFor(sky[place], dry), Number.POSITIVE_INFINITY);
  }
}
ok("the rain keeps its times in 500 villages");
```

- [ ] **Step 2: Ver o teste falhar**

Run: `node site/test/village.mjs`
Expected: FAIL com `ERR_MODULE_NOT_FOUND` em `luck.js`.

- [ ] **Step 3: Implementar**

Criar `site/assets/village/rules.js`:

```js
// Every number of the village. Times are seconds of their lives: five of them go by in each of ours.
/** Change it when a rule changes: a match recorded with other rules can't be lived again. */
export const VERSION = 1;

const REAL = 5;
const MINUTE = 60 * REAL;

/** How long a match takes, and when the last rain is over. */
export const LENGTH = 15 * MINUTE;
export const LAST_RAIN = 12 * MINUTE;

export const FAMILIES = 12;
export const SHELTERS = 3;
/** Lives that can end in peace: twelve, and the heirs of the four old ones. */
export const LIVES = 16;

// Who is who, by the number of the family.
export const fearsThorns = (family) => family % 2 === 0;
export const isHeir = (family) => family % 3 === 0;
export const isOld = (family) => family % 3 === 1;
export const comesLate = (family) => family >= 8;

/** When each of the four that come by the road arrives, from the first to the last. */
export const ROAD = [
  [120 * REAL, 200 * REAL],
  [220 * REAL, 300 * REAL],
  [320 * REAL, 400 * REAL],
  [420 * REAL, 500 * REAL],
];
/** When the old ones die. Who comes by the road has some time here first. */
export const OLD_AGE = [5 * MINUTE, 11 * MINUTE];
export const TIME_HERE = 3 * MINUTE;

/** Before the match: time in peace at a place, then this many blows. */
export const PEACE = [0, 140 * REAL];
export const BLOWS = [2, 5];
/** A fear that asks for less or more calm than this is drawn again. */
export const FEAR = [1 * MINUTE, 10 * MINUTE];

/** From home to a place, or back. */
export const WALK = 5 * REAL;
export const FIRST_RAIN = [30 * REAL, 140 * REAL];
export const RAIN = [30 * REAL, 50 * REAL];
export const DRY = [50 * REAL, 140 * REAL];

/** In the thorns nothing grows, so they eat from the basket when they are this hungry. */
export const HUNGRY = 0.45;
```

Criar `site/assets/village/luck.js`:

```js
// Luck that a seed decides. Each subject has its own stream, so nothing the player does can change anyone's luck.

/** A stream of numbers from 0 to 1, for a subject: luck(seed, "rain", 2). The same words give the same numbers. */
export function luck(...subject) {
  let state = 2166136261;
  for (const letter of subject.join(" ")) state = Math.imul(state ^ letter.charCodeAt(0), 16777619);
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let mixed = Math.imul(state ^ (state >>> 15), 1 | state);
    mixed = (mixed + Math.imul(mixed ^ (mixed >>> 7), 61 | mixed)) ^ mixed;
    return ((mixed ^ (mixed >>> 14)) >>> 0) / 4294967296;
  };
}

/** A whole number from `least` to `most`, both included. */
export const between = ([least, most], roll) => least + Math.floor(roll() * (most - least + 1));
```

Criar `site/assets/village/sky.js`:

```js
// The rain of a match. It is decided before it begins, and the player sees all of it.
import { BRAMBLES, THORNS } from "../places.js";
import { between, luck } from "./luck.js";
import { DRY, FIRST_RAIN, LAST_RAIN, RAIN } from "./rules.js";

/** The rains of each dangerous place, as [first second, first dry second]. */
export function forecast(seed) {
  const rainsAt = (place) => {
    const roll = luck(seed, "rain", place);
    const rains = [];
    for (let from = between(FIRST_RAIN, roll); from + RAIN[0] <= LAST_RAIN; ) {
      const to = Math.min(LAST_RAIN, from + between(RAIN, roll));
      rains.push([from, to]);
      from = to + between(DRY, roll);
    }
    return rains;
  };
  return { [THORNS]: rainsAt(THORNS), [BRAMBLES]: rainsAt(BRAMBLES) };
}

/** Seconds until it rains: 0 if it is raining, Infinity if it won't rain again. */
export function dryFor(rains, now) {
  const next = rains.find(([, to]) => to > now);
  return next ? Math.max(0, next[0] - now) : Infinity;
}
```

- [ ] **Step 4: Ver o teste passar**

Run: `node site/test/village.mjs`
Expected: duas linhas `ok`, a última `the rain keeps its times in 500 villages`.

- [ ] **Step 5: Commit**

```bash
git add site/assets/village site/test/village.mjs
git commit -m "feat(village): decide the numbers, the luck and the rain" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

### Task 3: O medo e o passado

**Files:**
- Create: `site/assets/village/fear.js`, `site/assets/village/past.js`
- Test: `site/test/village.mjs`

**Interfaces:**
- Consumes: `soul.places` (tarefa 1), `rules.js` e `luck.js` (tarefa 2), `calmNeeded(before, harms)` de `assets/game/notebook.js`,
  `hostile(place)` de `assets/places.js`.
- Produces: `fearOf(soul, world) -> { place, left } | null`, com `left` em segundos inteiros, e `past(soul, seed, family) -> World`,
  uma alma na macieira que teme um lugar.

- [ ] **Step 1: Escrever o teste**

Trocar os imports de `site/test/village.mjs` por:

```js
import assert from "node:assert/strict";
import { TRUSTS } from "../assets/game/journal.js";
import { APPLE_TREE, BRAMBLES, THORNS } from "../assets/places.js";
import { fearOf } from "../assets/village/fear.js";
import { luck } from "../assets/village/luck.js";
import { past } from "../assets/village/past.js";
import * as rules from "../assets/village/rules.js";
import { dryFor, forecast } from "../assets/village/sky.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";
```

Acrescentar ao fim de `site/test/village.mjs`, depois de uma linha em branco:

```js
// The calm that is missing is the soul's own count: one second before the end she does not trust yet.
for (let family = 0; family < rules.FAMILIES; family++) {
  let world = past(soul, 1, family);
  const { place, left } = fearOf(soul, world);
  assert.equal(place, rules.fearsThorns(family) ? THORNS : BRAMBLES);
  assert(left >= rules.FEAR[0] && left <= rules.FEAR[1], `a fear of ${left} s`);
  assert.equal(soul.look(world).life, rules.isHeir(family) ? 2 : 1);
  assert.equal(soul.look(world).place, APPLE_TREE);
  if (family > 2) continue; // an heir, an old one and another: the count is the same for the rest
  const trust = () => soul.look(world).trust;
  world = soul.carry(world, place);
  for (let s = 0; s < left - 1; s++) world = soul.second(soul.feed(world), true, true);
  assert.equal(fearOf(soul, world).left, 1);
  assert(trust() < TRUSTS);
  world = soul.second(world, true, true);
  assert.equal(fearOf(soul, world), null);
  assert(trust() >= TRUSTS);
}
ok("the missing calm is what the soul needs to trust again, to the second");
```

- [ ] **Step 2: Ver o teste falhar**

Run: `(cd site/live && gleam build --target javascript) && node site/test/village.mjs`
Expected: FAIL com `ERR_MODULE_NOT_FOUND` em `fear.js`.

- [ ] **Step 3: Implementar**

Criar `site/assets/village/fear.js`:

```js
// What a dweller still fears, read from the soul. It is the rule of trust (src/viva/memory/safety.gleam) the other way
// round: not "how much does she trust?" but "how much calm is missing?".
import { calmNeeded } from "../game/notebook.js";
import { hostile } from "../places.js";

/** { place, left }, with the seconds of calm she still needs there, or null if she fears no place. */
export function fearOf(soul, world) {
  for (const { place, harms, lived, calm } of soul.places(world).toArray()) {
    const left = harms > 0 && hostile(place) ? Math.ceil(calmNeeded(lived - calm, harms) - calm) : 0;
    if (left > 0) return { place, left };
  }
  return null;
}
```

Criar `site/assets/village/past.js`:

```js
// What a dweller lived before the match: some time in peace at a place, and then the blows that made it a place to fear.
import { APPLE_TREE, BRAMBLES, THORNS } from "../places.js";
import { fearOf } from "./fear.js";
import { between, luck } from "./luck.js";
import { BLOWS, FEAR, fearsThorns, HUNGRY, isHeir, PEACE } from "./rules.js";

/** Twelve families, each with room for twenty tries, and a thousand numbers for each village: no two souls meet. */
const TRIES = 20;
const soulSeed = (seed, family, attempt) => 20_000_000 + seed * 1000 + family * TRIES + attempt;

/** A soul that fears one place, back at the apple tree. The same seed and family always give the same one. */
export function past(soul, seed, family) {
  for (let attempt = 0; attempt < TRIES; attempt++) {
    const roll = luck(seed, "past", family, attempt);
    let world = soul.carry(soul.new$(soulSeed(seed, family, attempt)), fearsThorns(family) ? THORNS : BRAMBLES);
    const live = (calm) => {
      if (soul.look(world).satiety < HUNGRY) world = soul.feed(world);
      world = soul.second(world, true, calm);
      return soul.look(world);
    };
    for (let peace = between(PEACE, roll); peace > 0; peace--) live(true);
    for (let blows = between(BLOWS, roll); blows > 0; ) {
      const { event, dead } = live(false);
      if (dead) break;
      if (event === "hurt") blows--;
    }
    const fear = soul.look(world).dead ? null : fearOf(soul, world);
    if (!fear || fear.left < FEAR[0] || fear.left > FEAR[1]) continue;
    return soul.carry(isHeir(family) ? soul.next_life(world) : world, APPLE_TREE);
  }
  throw new Error(`no past for family ${family} of village ${seed}`);
}
```

- [ ] **Step 4: Ver o teste passar**

Run: `node site/test/village.mjs`
Expected: três linhas `ok`, a última `the missing calm is what the soul needs to trust again, to the second`.

- [ ] **Step 5: Commit**

```bash
git add site/assets/village site/test/village.mjs
git commit -m "feat(village): give each dweller a past and a fear" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

### Task 4: A partida

**Files:**
- Create: `site/assets/village/village.js`
- Test: `site/test/village.mjs`

**Interfaces:**
- Consumes: tudo das tarefas 2 e 3, `RISK` de `assets/game/pace.js` e `lacking(view)` de `assets/game/body.js`.
- Produces: `begin(soul, seed) -> match` e `replay(soul, record) -> match | null`. Um `match` tem:
  - `second() -> string[]`: um segundo de todos. Responde o que pode pedir uma escolha: `"came"`, `"died"`, `"free"`, `"dry"`, `"over"`.
  - `skip(limit) -> string[]`: segundos até um desses, no máximo `limit`. `[]` se nada aconteceu.
  - `order("shelter", family, shelter)` e `order("leave", family)` `-> { ok: true } | { ok: false, why }`, com `why` em
    `"busy" | "taken" | "rain" | "calm" | "over"`.
  - `view`, congelado: `{ seed, now, over, stops, sky, coming, shelters: (family | null)[], dwellers }`. Cada morador tem
    `{ family, life, state, shelter, goal, walk, old, fears, ready, body }`, e `state` é `"home" | "going" | "inside" | "back" | "dead"`.
    Quem ainda está na estrada só aparece na conta `coming`.
  - `facts`: lista de `{ at, what, family, life, … }`, com `what` em `came sent called healed needed died born lost`.
  - `record() -> { version, seed, seconds, orders: [at, name, ...rest][] }`.

- [ ] **Step 1: Escrever o teste**

Em `site/test/village.mjs`, pôr este import logo antes do de `../live/build/…/viva_live.mjs`:

```js
import { begin, replay } from "../assets/village/village.js";
```

Acrescentar ao fim de `site/test/village.mjs`, depois de uma linha em branco:

```js
// Each refusal, which changes nothing.
{
  const match = begin(soul, 1);
  const refused = (why, name, ...rest) => {
    const before = [match.view, match.facts, match.record()];
    assert.deepEqual(match.order(name, ...rest), { ok: false, why });
    assert.deepEqual([match.view, match.facts, match.record()], before);
  };
  const first = (test) => match.view.dwellers.find(test);
  refused("busy", "shelter", rules.FAMILIES - 1, 0); // still on the road
  refused("busy", "shelter", 99, 0);
  refused("busy", "leave", 0);
  refused("taken", "shelter", 0, rules.SHELTERS);
  refused("taken", "shelter", 0, -1);
  const one = first((who) => who.ready).family;
  assert.deepEqual(match.order("shelter", one, 0), { ok: true });
  refused("busy", "shelter", one, 1); // a second click
  refused("busy", "leave", one); // on the way
  refused("taken", "shelter", first((who) => who.ready).family, 0);
  const { place } = first((who) => who.family === one).fears;
  const dry = () => dryFor(match.view.sky[place], match.view.now);
  while (dry() > rules.WALK + 1) match.second();
  assert(first((who) => who.state === "home" && who.fears.place === place).ready, "the last second to set out");
  match.second();
  refused("rain", "shelter", first((who) => who.state === "home" && who.fears.place === place).family, 1);
  refused("rain", "leave", one);
  while (match.view.dwellers.some((who) => who.family === one && who.fears)) match.second();
  while (first((who) => who.family === one).state !== "home") match.second();
  refused("calm", "shelter", one, 0);
  while (!match.view.over) match.skip(1000);
  refused("over", "shelter", one, 0);
  assert.deepEqual(match.second(), []);
  assert.equal(match.view.now, rules.LENGTH);
  assert.equal(replay(soul, { ...match.record(), version: rules.VERSION + 1 }), null);
}
ok("every refusal says why and changes nothing");

// Called back before healing: the calm already lived there still counts.
{
  const match = begin(soul, 2);
  const who = () => match.view.dwellers.find(({ family }) => family === one);
  const one = match.view.dwellers.find(({ ready, fears }) => ready && fears.left > 500).family;
  const { left } = who().fears;
  match.order("shelter", one, 0);
  while (who().state !== "inside") match.second();
  for (let s = 0; s < 100; s++) match.second();
  while (!match.order("leave", one).ok) match.second();
  const kept = who().fears.left;
  assert(kept <= left - 100);
  assert.equal(match.view.shelters[0], null);
  while (who().state !== "home") match.second();
  assert.equal(who().body.place, APPLE_TREE);
  const home = who().fears.left;
  assert(home < kept, "the walk back begins where the calm was lived, so its first seconds count");
  for (let s = 0; s < 50; s++) match.second();
  assert.equal(who().fears.left, home);
}
ok("who is called back keeps the calm already lived");

// An old one dies on the way, and another one in the shelter: the shelter is free, and the heir is at home.
for (const [state, before] of [
  ["going", 10],
  ["inside", 200],
]) {
  const match = begin(soul, 3);
  const old = match.view.dwellers.find((who) => who.old !== null && who.fears.left > before).family;
  const who = () => match.view.dwellers.find(({ family }) => family === old);
  while (who().old > before || !who().ready) match.second();
  assert(match.order("shelter", old, 0).ok);
  while (who().old > 1) match.second();
  assert.equal(who().state, state);
  const { left } = who().fears;
  while (who().life === 1) match.second();
  const { life, walk, old: ends, fears, body } = who();
  assert.deepEqual([who().state, life, walk, ends, body.place], ["home", 2, 0, null, APPLE_TREE]);
  assert(fears.left <= left && fears.left >= left - 1);
  assert.equal(match.view.shelters[0], null);
  assert.deepEqual(match.view.stops, ["died"]);
}
ok("who dies on the way or in the shelter leaves it free, and the heir begins at home");
```

- [ ] **Step 2: Ver o teste falhar**

Run: `node site/test/village.mjs`
Expected: FAIL com `ERR_MODULE_NOT_FOUND` em `village.js`.

- [ ] **Step 3: Implementar**

Criar `site/assets/village/village.js`:

```js
// One match: twelve families, three shelters and what the player asked for. It changes the world around the souls (where
// they are, an apple, the next life) and nothing in them. No screen here.
// A match is its seed plus the orders and when they came, so `replay` lives it again.

import { lacking } from "../game/body.js";
import { RISK } from "../game/pace.js";
import { APPLE_TREE, BRAMBLES, THORNS } from "../places.js";
import { fearOf } from "./fear.js";
import { between, luck } from "./luck.js";
import { past } from "./past.js";
import {
  comesLate,
  FAMILIES,
  HUNGRY,
  isOld,
  LENGTH,
  OLD_AGE,
  ROAD,
  SHELTERS,
  TIME_HERE,
  VERSION,
  WALK,
} from "./rules.js";
import { dryFor, forecast } from "./sky.js";

const DANGEROUS = [THORNS, BRAMBLES];

/**
 * States of a dweller: "coming" by the road, "home", "going" to a shelter, "inside" it, "back" on the way home, "dead".
 * `family` never changes; `life` is 1, or 2 after an old one dies. `walk`: seconds until they arrive. `ends`: when an old
 * one dies, or null. `fears`: kept here because only a second in that place can change it.
 */
function settle(soul, seed, family) {
  const roll = luck(seed, "time", family);
  const comes = comesLate(family) ? between(ROAD[family - (FAMILIES - ROAD.length)], roll) : 0;
  const ends = isOld(family) ? Math.max(between(OLD_AGE, roll), comes ? comes + TIME_HERE : 0) : null;
  const world = past(soul, seed, family);
  const state = comes ? "coming" : "home";
  return { family, life: 1, world, fears: fearOf(soul, world), state, shelter: null, goal: null, walk: 0, comes, ends };
}

export function begin(soul, seed) {
  const sky = forecast(seed);
  const dwellers = Array.from({ length: FAMILIES }, (_, family) => settle(soul, seed, family));
  const orders = [];
  const facts = [];
  let now = 0;
  let stops = [];
  let seen = null;

  const note = (what, { family, life }, more = {}) =>
    facts.push(Object.freeze({ at: now, what, family, life, ...more }));
  const holder = (shelter) => dwellers.find((dweller) => dweller.shelter === shelter) ?? null;
  const anyFree = () => Array.from({ length: SHELTERS }, (_, shelter) => holder(shelter)).includes(null);
  /** Nobody walks in the rain: whoever leaves now has to arrive before it starts. */
  const open = (place) => dryFor(sky[place], now) > WALK;
  const wanted = (place) => anyFree() && dwellers.some((who) => who.state === "home" && who.fears?.place === place);
  let paths = DANGEROUS.map(open);
  for (const dweller of dwellers) if (dweller.state === "home") note("came", dweller, { left: dweller.fears.left });

  const goHome = (dweller) => Object.assign(dweller, { state: "back", shelter: null, walk: WALK });

  const ORDERS = {
    /** Send someone from home to an empty shelter, which goes where their fear is. */
    shelter(family, shelter) {
      const dweller = dwellers[family];
      if (dweller?.state !== "home") return "busy";
      if (!(shelter >= 0 && shelter < SHELTERS) || holder(shelter)) return "taken";
      if (!dweller.fears) return "calm";
      const { place } = dweller.fears;
      if (!open(place)) return "rain";
      Object.assign(dweller, { state: "going", shelter, walk: WALK, goal: place });
      note("sent", dweller, { shelter, place });
      return null;
    },
    /** Call someone back before they heal. The calm they lived there still counts. */
    leave(family) {
      const dweller = dwellers[family];
      if (dweller?.state !== "inside") return "busy";
      if (!open(dweller.goal)) return "rain";
      note("called", dweller);
      goHome(dweller);
      return null;
    },
  };

  /** The old one dies and the heir is born at the apple tree, with the same calm still missing. */
  function pass(dweller) {
    note("died", dweller, { left: dweller.fears?.left ?? 0 });
    const world = soul.carry(soul.next_life(dweller.world), APPLE_TREE);
    const life = dweller.life + 1;
    Object.assign(dweller, {
      life,
      world,
      fears: fearOf(soul, world),
      state: "home",
      shelter: null,
      walk: 0,
      ends: null,
    });
    note("born", dweller, { left: dweller.fears?.left ?? 0 });
  }

  function arrive(dweller) {
    const inside = dweller.state === "going";
    dweller.world = soul.carry(dweller.world, inside ? dweller.goal : APPLE_TREE);
    dweller.state = inside ? "inside" : "home";
  }

  function live(dweller) {
    // Nobody is in the open when it rains, so no blow can reach them: the second is always calm.
    dweller.world = soul.second(dweller.world, true, true);
    const view = soul.look(dweller.world);
    if (view.dead) {
      note("lost", dweller, { left: dweller.fears?.left ?? 0, cause: view.cause });
      Object.assign(dweller, { state: "dead", shelter: null, walk: 0, ends: null });
      return;
    }
    // On the way back the body is still there for a while, and that calm counts too.
    if (view.place === dweller.fears?.place) {
      dweller.fears = fearOf(soul, dweller.world);
      if (!dweller.fears) note("healed", dweller);
    }
    if (dweller.state !== "inside") return;
    const needs = view.stress >= RISK && lacking(view).length > 0;
    if ((!dweller.fears || needs) && open(dweller.goal)) {
      if (dweller.fears) note("needed", dweller);
      goHome(dweller);
    }
  }

  /** One second of everyone. Answers why `skip` would stop here. */
  function second() {
    if (now >= LENGTH) return [];
    const free = anyFree();
    const reasons = new Set();
    const awake = [];
    for (const dweller of dwellers) {
      if (dweller.state === "dead" || dweller.comes > now) continue;
      if (dweller.state === "coming") {
        dweller.state = "home";
        note("came", dweller, { left: dweller.fears.left });
        reasons.add("came");
      }
      if (dweller.ends !== null && now >= dweller.ends) {
        pass(dweller);
        reasons.add("died");
        continue; // the heir lives from the next second on
      }
      if (dweller.walk > 0 && --dweller.walk === 0) arrive(dweller);
      if (dweller.state === "inside" && dweller.goal === THORNS && soul.look(dweller.world).satiety < HUNGRY)
        dweller.world = soul.feed(dweller.world);
      awake.push(dweller);
    }
    for (const dweller of awake) live(dweller);
    if (awake.some((dweller) => dweller.state === "dead")) reasons.add("died");
    now += 1;
    if (!free && anyFree()) reasons.add("free");
    const were = paths;
    paths = DANGEROUS.map(open);
    if (DANGEROUS.some((place, i) => paths[i] && !were[i] && wanted(place))) reasons.add("dry");
    if (now >= LENGTH) reasons.add("over");
    stops = [...reasons];
    seen = null;
    return stops;
  }

  /** What the page can see. Nothing in it changes the match. */
  function read() {
    seen ??= Object.freeze({
      seed,
      now,
      over: now >= LENGTH,
      /** Why `skip` would stop here: "came", "died", "free", "dry", "over". */
      stops: Object.freeze(stops),
      sky,
      coming: dwellers.filter((dweller) => dweller.state === "coming").length,
      shelters: Object.freeze(Array.from({ length: SHELTERS }, (_, shelter) => holder(shelter)?.family ?? null)),
      dwellers: Object.freeze(
        dwellers
          .filter((dweller) => dweller.state !== "coming")
          .map((dweller) => {
            const { family, life, state, shelter, goal, walk, ends, fears, world } = dweller;
            const ready = state === "home" && fears !== null && open(fears.place);
            return Object.freeze({
              family,
              life,
              state,
              shelter,
              /** The place of their shelter, or of the one they are coming back from. */
              goal: state === "home" ? null : goal,
              walk,
              /** Seconds an old one has left, or null. */
              old: ends === null ? null : ends - now,
              fears: fears && Object.freeze(fears),
              /** Can they set out now? Only the rain and the state count here, not whether a shelter is empty. */
              ready: ready || (state === "inside" && open(dweller.goal)),
              body: Object.freeze(soul.look(world)),
            });
          }),
      ),
    });
    return seen;
  }

  return {
    get view() {
      return read();
    },
    /** What happened so far, for story.js. */
    get facts() {
      return [...facts];
    },
    second,
    /** Seconds until something may ask for a choice, at most `limit` of them. Answers why it stopped, or []. */
    skip(limit) {
      for (let left = limit; left > 0 && now < LENGTH; left--) if (second().length) return stops;
      return [];
    },
    /** order("shelter", family, shelter) or order("leave", family). It is done at once, or it says why not. */
    order(name, ...rest) {
      const why = now >= LENGTH ? "over" : ORDERS[name](...rest);
      if (why) return { ok: false, why };
      orders.push([now, name, ...rest]);
      seen = null;
      return { ok: true };
    },
    /** Enough to live all of this again. */
    record: () => ({ version: VERSION, seed, seconds: now, orders: orders.map((order) => [...order]) }),
  };
}

/** Live a recorded match again. Null if it was played with other rules. */
export function replay(soul, { version, seed, seconds, orders }) {
  if (version !== VERSION) return null;
  const match = begin(soul, seed);
  const until = (at) => {
    while (match.view.now < at) match.second();
  };
  for (const [at, name, ...rest] of orders) {
    until(at);
    match.order(name, ...rest);
  }
  until(seconds);
  return match;
}
```

- [ ] **Step 4: Ver o teste passar**

Run: `node site/test/village.mjs`
Expected: seis linhas `ok`, a última `who dies on the way or in the shelter leaves it free, and the heir begins at home`. Leva uns 12 s.

- [ ] **Step 5: Commit**

```bash
git add site/assets/village site/test/village.mjs
git commit -m "feat(village): play a match, one second at a time" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

### Task 5: A história de cada vida, e partidas inteiras

**Files:**
- Create: `site/assets/village/story.js`, `site/test/village-matches.mjs`
- Modify: `.github/workflows/ci.yml`
- Test: `site/test/village.mjs`

**Interfaces:**
- Consumes: `match.facts` e `match.view` (tarefa 4).
- Produces: `story(facts, view) -> { peace, of, lives }`. Cada vida é `{ family, life, began, left, calm, sent, gift, alone, died,
  cause, peace }`; `alone` é o medo que sobraria sem o jogador.

- [ ] **Step 1: Escrever o teste da história**

Em `site/test/village.mjs`, pôr este import logo antes do de `../assets/village/village.js`:

```js
import { story } from "../assets/village/story.js";
```

Acrescentar ao fim de `site/test/village.mjs`, depois de uma linha em branco:

```js
// The story of a match made by hand: what the heir got, and what would be left without the player.
{
  const facts = [
    { what: "came", family: 0, life: 1, left: 900 },
    { what: "came", family: 1, life: 1, left: 600 },
    { what: "came", family: 2, life: 1, left: 300 },
    { what: "sent", family: 0, life: 1 },
    { what: "sent", family: 1, life: 1 },
    { what: "called", family: 1, life: 1 },
    { what: "died", family: 1, life: 1, left: 250, at: 2000 },
    { what: "born", family: 1, life: 2, left: 250, at: 2000 },
    { what: "lost", family: 2, life: 1, left: 0, at: 3000, cause: "hunger" },
  ];
  const view = {
    dwellers: [
      { family: 0, life: 1, state: "home", fears: null },
      { family: 1, life: 2, state: "inside", fears: { left: 100 } },
      { family: 2, life: 1, state: "dead", fears: null },
    ],
  };
  const usual = { sent: 0, gift: 0, died: null, cause: "", peace: false };
  assert.deepEqual(story(facts, view), {
    peace: 1,
    of: rules.LIVES,
    lives: [
      { ...usual, family: 0, life: 1, began: 900, left: 0, calm: 900, sent: 1, alone: 900, peace: true },
      { ...usual, family: 1, life: 1, began: 600, left: 250, calm: 350, sent: 1, alone: 600, died: 2000 },
      { ...usual, family: 1, life: 2, began: 250, left: 100, calm: 150, gift: 350, alone: 600 },
      // Hunger took them without fear, and that is not peace.
      { ...usual, family: 2, life: 1, began: 300, left: 0, calm: 300, alone: 300, died: 3000, cause: "hunger" },
    ],
  });
}
ok("the story tells what each one lived, what the heir got and what would be left without the player");
```

- [ ] **Step 2: Ver o teste falhar**

Run: `node site/test/village.mjs`
Expected: FAIL com `ERR_MODULE_NOT_FOUND` em `story.js`.

- [ ] **Step 3: Implementar**

Criar `site/assets/village/story.js`:

```js
// How each life of a match went, as facts. It adds nothing that did not happen, and it judges nobody: the page finds the
// words.
import { LIVES } from "./rules.js";

/**
 * `facts` and `view` come from a match that is over. One entry for each life, family by family. Times are seconds.
 *   began, left   calm that was missing when this life began here, and when it ended or the match did
 *   calm          calm lived in a shelter, which is the only thing that heals
 *   sent          how many times they were sent to a shelter
 *   gift          calm the life before had already lived for this one, or 0
 *   alone         what would be missing without the player: nobody goes back to a place they fear, so nothing heals
 *   died, cause   when this life ended, or null; the cause is "" for old age
 */
export function story(facts, view) {
  const lives = new Map();
  const of = ({ family, life }) => lives.get(`${family} ${life}`);
  for (const fact of facts) {
    const { what, family, life, at, left } = fact;
    if (what === "came" || what === "born") {
      const before = of({ family, life: life - 1 });
      const alone = before ? before.alone : left;
      const gift = before ? before.calm : 0;
      lives.set(`${family} ${life}`, {
        family,
        life,
        began: left,
        left,
        calm: 0,
        sent: 0,
        gift,
        alone,
        died: null,
        cause: "",
      });
    }
    if (what === "sent") of(fact).sent += 1;
    if (what === "died" || what === "lost") close(of(fact), left, at, fact.cause);
  }
  for (const dweller of view.dwellers) if (dweller.state !== "dead") close(of(dweller), dweller.fears?.left ?? 0);
  const all = [...lives.values()].sort((a, b) => a.family - b.family || a.life - b.life);
  for (const life of all) life.peace = life.left === 0 && life.cause === "";
  return { peace: all.filter((life) => life.peace).length, of: LIVES, lives: all };
}

function close(life, left, died = null, cause = "") {
  Object.assign(life, { left, died, cause, calm: life.began - left });
}
```

- [ ] **Step 4: Ver o teste passar**

Run: `node site/test/village.mjs`
Expected: sete linhas `ok`.

- [ ] **Step 5: Escrever o teste das partidas inteiras**

Ele joga com um jogador que olha idade e medo, um que cura sempre o medo maior, um distraído e ninguém. Os limites do equilíbrio
são os da especificação.

Criar `site/test/village-matches.mjs`:

```js
// Whole matches of the village, by automatic players, with the real souls. It is slow, so each match goes to a worker.
// Run after `gleam build` in site/live:
//   node site/test/village-matches.mjs
import assert from "node:assert/strict";
import { availableParallelism } from "node:os";
import { isMainThread, parentPort, Worker } from "node:worker_threads";
import { TRUSTS } from "../assets/game/journal.js";
import { APPLE_TREE, BRAMBLES, THORNS } from "../assets/places.js";
import { fearOf } from "../assets/village/fear.js";
import { luck } from "../assets/village/luck.js";
import { past } from "../assets/village/past.js";
import * as rules from "../assets/village/rules.js";
import { dryFor } from "../assets/village/sky.js";
import { story } from "../assets/village/story.js";
import { begin, replay } from "../assets/village/village.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";

const raining = (sky, place, now) => dryFor(sky[place], now) === 0;

// ---------------------------------------------------------------- players

/** Who goes next, for each way to choose. "age": the old ones who still have time, then the smallest fear. */
const CHOICES = {
  nobody: () => [],
  biggest: (waiting) => waiting.sort((a, b) => b.fears.left - a.fears.left),
  age: (waiting) => {
    const rank = (who) => (who.old === null ? 1 : rules.WALK + who.fears.left < who.old ? 0 : 2);
    const size = (who) => (rank(who) === 0 ? who.old : who.fears.left);
    return waiting.sort((a, b) => rank(a) - rank(b) || size(a) - size(b));
  },
};

/** One order, if there is someone to send and somewhere to send them. */
function choose(match, choice) {
  const { dwellers, shelters } = match.view;
  const shelter = shelters.indexOf(null);
  if (shelter < 0) return false;
  const waiting = dwellers.filter((who) => who.state === "home" && who.fears);
  const next = CHOICES[choice](waiting).find((who) => who.ready);
  return next !== undefined && match.order("shelter", next.family, shelter).ok;
}

/** A whole match, looking at it every three of our seconds. */
function play(seed, choice) {
  const match = begin(soul, seed);
  for (let now = 0; now < rules.LENGTH; now++) {
    if (choice !== "nobody" && now % 15 === 0) choose(match, choice);
    match.second();
  }
  return match;
}

// ---------------------------------------------------------------- slow parts, each in a worker

const JOBS = {
  /** The villages of some seeds, only as they begin. */
  begins: (from, to) => {
    const fears = [];
    for (let seed = from; seed < to; seed++)
      for (let family = 0; family < rules.FAMILIES; family++) {
        const world = past(soul, seed, family);
        fears.push({ family, fear: fearOf(soul, world), view: soul.look(world) });
      }
    return fears;
  },
  score: (seed, choice) => {
    const match = play(seed, choice);
    return story(match.facts, match.view).peace;
  },
  /** With no orders, every fear ends as big as it began. */
  untouched: (seed) => {
    const match = play(seed, "nobody");
    return story(match.facts, match.view).lives.map(({ began, left, alone }) => [began, left, alone]);
  },
  /** A careless player: random orders at random times, several in the same pause, and a look at every second. */
  careless: (seed) => {
    const match = begin(soul, seed);
    const roll = luck(seed, "careless");
    const pick = (many) => Math.floor(roll() * many);
    const wrong = [];
    for (let now = 0; now < rules.LENGTH; now++) {
      for (let orders = roll() < 0.05 ? 1 + pick(4) : 0; orders > 0; orders--) {
        const before = match.view.dwellers.map((who) => who.body);
        const family = pick(rules.FAMILIES);
        if (roll() < 0.8) match.order("shelter", family, pick(rules.SHELTERS));
        else match.order("leave", family);
        const moved = match.view.dwellers.findIndex((who, i) => !sameBody(who.body, before[i]));
        if (moved >= 0) wrong.push(`second ${now}: an order changed how ${moved} feels`);
      }
      match.second();
      const { sky, dwellers, shelters } = match.view;
      for (const who of dwellers) {
        if (who.body.place !== APPLE_TREE && (who.fears !== null) !== who.body.trust < TRUSTS)
          wrong.push(`second ${now}: the page and the soul disagree about ${who.family}`);
        if (who.body.event === "hurt") wrong.push(`second ${now}: ${who.family} was hurt`);
        const walks = who.state === "going" || who.state === "back";
        // The view is taken after the second, so the step they just took was in second `now`.
        if (walks && who.walk < rules.WALK && raining(sky, who.goal, now))
          wrong.push(`second ${now}: ${who.family} walks in the rain`);
        if ((who.state === "going" || who.state === "inside") !== (who.shelter !== null))
          wrong.push(`second ${now}: ${who.family} is ${who.state} with shelter ${who.shelter}`);
      }
      const taken = shelters.filter((family) => family !== null);
      if (new Set(taken).size !== taken.length) wrong.push(`second ${now}: one dweller in two shelters`);
    }
    for (const [i, died] of match.facts.entries())
      if (died.what === "died") {
        const born = match.facts[i + 1];
        if (born.what !== "born" || born.family !== died.family || born.left !== died.left)
          wrong.push(`${died.family} left ${died.left} s and the heir got ${born.left}`);
      }
    return { wrong: wrong.slice(0, 5), orders: match.record().orders.length };
  },
  /** Jumping from stop to stop, and living the same match again one second at a time. */
  again: (seed) => {
    const match = begin(soul, seed);
    while (!match.view.over) {
      while (choose(match, "age"));
      match.skip(200);
    }
    const copy = replay(soul, JSON.parse(JSON.stringify(match.record())));
    assert.deepEqual(copy.view, match.view);
    assert.deepEqual(copy.facts, match.facts);
    return match.record().orders.length;
  },
};
const sameBody = (a, b) => Object.keys(a).every((key) => key === "event" || Object.is(a[key], b[key]));

if (!isMainThread)
  parentPort.on("message", ({ job, name, args }) => parentPort.postMessage({ job, answer: JOBS[name](...args) }));

/** Runs the jobs on every core but one, and answers in their order. */
function work(jobs) {
  return new Promise((resolve, reject) => {
    const answers = [];
    let sent = 0;
    let done = 0;
    for (let i = 0; i < Math.max(1, Math.min(jobs.length, availableParallelism() - 1)); i++) {
      const worker = new Worker(new URL(import.meta.url));
      const next = () => {
        if (sent === jobs.length) return worker.terminate();
        const [name, ...args] = jobs[sent];
        worker.postMessage({ job: sent++, name, args });
      };
      worker.on("message", ({ job, answer }) => {
        answers[job] = answer;
        if (++done === jobs.length) resolve(answers);
        next();
      });
      worker.on("error", reject);
      next();
    }
  });
}

if (isMainThread) {
  const ok = (what) => console.log(`ok  ${what}`);
  const SCORED = [101, 102, 103, 104, 105, 106];
  const CARELESS = [201, 202, 203];
  const jobs = [
    ...SCORED.flatMap((seed) => [
      ["score", seed, "age"],
      ["score", seed, "biggest"],
    ]),
    ...CARELESS.map((seed) => ["careless", seed]),
    ["again", 301],
    ["again", 302],
    ["untouched", 401],
    ...[0, 1, 2, 3].map((part) => ["begins", 1 + part * 10, 11 + part * 10]),
  ];
  const answers = await work(jobs);
  const of = (name, choice) => answers.filter((_, i) => jobs[i][0] === name && (!choice || jobs[i][2] === choice));

  const starts = of("begins").flat();
  for (const { family, fear, view } of starts) {
    assert.equal(fear.place, rules.fearsThorns(family) ? THORNS : BRAMBLES);
    assert(fear.left >= rules.FEAR[0] && fear.left <= rules.FEAR[1], `a fear of ${fear.left} s`);
    assert.equal(view.life, rules.isHeir(family) ? 2 : 1);
    assert.equal(view.place, APPLE_TREE);
  }
  ok(`${starts.length} dwellers of 40 villages begin with a fear that can heal`);

  for (const lives of of("untouched")) {
    assert.equal(lives.length, rules.LIVES);
    for (const [began, left, alone] of lives) assert(began === left && left === alone && left > 0);
  }
  ok("with no orders, every fear ends as big as it began");

  for (const { wrong, orders } of of("careless")) {
    assert.deepEqual(wrong, []);
    assert(orders > 10);
  }
  ok(`${CARELESS.length} careless players: nobody is hurt or walks in the rain, and every heir gets what was left`);

  assert(of("again").every((orders) => orders >= 5));
  ok("a match with jumps is the same one, second by second");

  const mean = (scores) => scores.reduce((a, b) => a + b, 0) / scores.length;
  const [age, biggest] = [mean(of("score", "age")), mean(of("score", "biggest"))];
  assert(age >= 8, `looking at age and fear saves ${age}`);
  assert(age - biggest >= 3, `${age} against ${biggest}`);
  ok(
    `lives in peace, of ${rules.LIVES}: ${age.toFixed(1)} looking at age and fear, ${biggest.toFixed(1)} the biggest fear first`,
  );
}
```

- [ ] **Step 6: Rodar**

Run: `node site/test/village-matches.mjs`
Expected: cinco linhas `ok`, a última `lives in peace, of 16: 11.0 looking at age and fear, 5.8 the biggest fear first`. Leva uns
35 s nesta máquina. Na CI, com menos núcleos, vai levar mais; ainda não medimos.

- [ ] **Step 7: Rodar também na CI**

Aplicar com `git apply`:

```diff
diff --git a/.github/workflows/ci.yml b/.github/workflows/ci.yml
index 5730278..034778b 100644
--- a/.github/workflows/ci.yml
+++ b/.github/workflows/ci.yml
@@ -166,6 +166,10 @@ jobs:
       - name: Test the game of the home page
         run: node site/test/game.mjs
 
+      # Whole matches of the village, with the real souls.
+      - name: Test the rules of the village
+        run: node site/test/village.mjs && node site/test/village-matches.mjs
+
       # The WebAssembly kernel must give the same numbers as the Gleam code it copies.
       - name: Compare the kernel with Gleam
         run: node site/kernel/test/parity.mjs
```

- [ ] **Step 8: Commit**

```bash
git add site/assets/village site/test .github/workflows/ci.yml
git commit -m "feat(village): tell how each life went, and test whole matches" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

### Task 6: A página para jogar

**Files:**
- Create: `site/village/words.js`, `site/village/play.html`, `site/village/play.css`, `site/village/play.js`, `site/village/build.sh`,
  `site/test/village-page.mjs`
- Modify: `Makefile`, `site/README.md`, `AGENTS.md`
- Test: `site/test/village.mjs` (frases) e `site/test/village-page.mjs` (página)

**Interfaces:**
- Consumes: `begin`, `story`, `LENGTH`, `between`, `luck`, `clock` e `NORMAL` de `assets/game/pace.js`, `site/live/bundle.sh`.
- Produces: `make village`, que serve `http://127.0.0.1:8130/village/play.html`. `?seed=7` abre o vilarejo número 7.

- [ ] **Step 1: Escrever o teste das frases**

Em `site/test/village.mjs`, pôr este import depois de todos os outros:

```js
import * as words from "../village/words.js";
```

Acrescentar ao fim de `site/test/village.mjs`, depois de uma linha em branco:

```js
// The words of the play page: the twelve have names of their own, and the end says what the story says.
for (let seed = 1; seed <= 50; seed++) {
  const name = words.naming(seed);
  const names = [1, 2].flatMap((life) => Array.from({ length: rules.FAMILIES }, (_, family) => name(family, life)));
  assert.equal(new Set(names).size, 2 * rules.FAMILIES);
  assert(names.indexOf("VIVA") >= 0 && names.indexOf("VIVA") < rules.FAMILIES);
}
assert.deepEqual([0, 1, 300, 301, 4500].map(words.clock), ["0:00", "0:01", "1:00", "1:01", "15:00"]);
{
  const name = words.naming(7);
  const old = { family: 1, life: 1, began: 600, left: 250, calm: 350, sent: 1, gift: 0, alone: 600, died: 2000 };
  assert.deepEqual(words.ending({ ...old, cause: "", peace: false }, name), {
    said: `Viveu 1:10 de calma no abrigo. Morreu com medo: faltavam 0:50, que ficaram para ${name(1, 2)}.`,
    without: "Sem você: teria terminado com 2:00 de medo.",
  });
  const heir = { family: 1, life: 2, began: 250, left: 0, calm: 250, sent: 1, gift: 350, alone: 600, died: null };
  assert.deepEqual(words.ending({ ...heir, cause: "", peace: true }, name), {
    said: `Recebeu de ${name(1, 1)} 1:10 de calma já vivida. Viveu 0:50 de calma no abrigo. Terminou sem medo.`,
    without: "Sem você: teria herdado 2:00 de medo.",
  });
  const waited = { family: 2, life: 1, began: 300, left: 300, calm: 0, sent: 0, gift: 0, alone: 300, died: null };
  assert.equal(
    words.ending({ ...waited, cause: "", peace: false }, name).said,
    "Esperou, e a ajuda não chegou. Ainda faltavam 1:00.",
  );
}
ok("everybody has a name, VIVA is one of the twelve, and the end says how each life went");
```

- [ ] **Step 2: Ver o teste falhar**

Run: `node site/test/village.mjs`
Expected: FAIL com `ERR_MODULE_NOT_FOUND` em `words.js`.

- [ ] **Step 3: Escrever as frases**

Criar `site/village/words.js`:

```js
// Every sentence of the playable page, in Portuguese. It only reads facts; the rules are in site/assets/village/.
import { BRAMBLES, THORNS } from "../assets/places.js";
import { between, luck } from "../assets/village/luck.js";

const NAMES = ["VIVA", "Tito", "Lia", "Bento", "Nina", "Otto", "Cora", "Davi", "Iara", "Ravi", "Maya", "Gil"];
const HEIRS = ["Luz", "Theo", "Ana", "Caio", "Mel", "Noel", "Rosa", "Ivo", "Jade", "Raul", "Dora", "Leo"];
const AT = { [THORNS]: "nos espinhos", [BRAMBLES]: "nas amoreiras" };
const OF = { [THORNS]: "dos espinhos", [BRAMBLES]: "das amoreiras" };
const TO = { [THORNS]: "para os espinhos", [BRAMBLES]: "para as amoreiras" };
const PLACE = { [THORNS]: "Espinhos", [BRAMBLES]: "Amoreiras" };

/** name(family, life), in another order in each village, so that nobody always has the same part. */
export function naming(seed) {
  const shuffled = (names) => {
    const roll = luck(seed, "names", names[0]);
    const left = [...names];
    return names.map(() => left.splice(between([0, left.length - 1], roll), 1)[0]);
  };
  const lives = [undefined, shuffled(NAMES), shuffled(HEIRS)];
  return (family, life = 1) => lives[life]?.[family] ?? "";
}

/** Their seconds, as minutes and seconds of our clock: "4:05". */
export function clock(seconds) {
  const real = Math.ceil(seconds / 5);
  return `${Math.floor(real / 60)}:${String(real % 60).padStart(2, "0")}`;
}

/** Where someone is and what is missing. */
export function status({ state, fears, goal, walk }) {
  const missing = fears && `faltam ${clock(fears.left)} de calma`;
  if (state === "dead") return "Morreu.";
  if (state === "going") return `Indo ${TO[goal]}. Chega em ${clock(walk)}.`;
  if (state === "back") return fears ? `Voltando para casa. Ainda ${missing}.` : "Sem medo, voltando para casa.";
  if (state === "inside" && fears) return `No abrigo, ${AT[goal]}: ${missing}.`;
  if (state === "inside") return "Sem medo. Espera a chuva passar para voltar.";
  return fears ? `Em casa. Medo ${OF[fears.place]}: ${missing}.` : "Em casa, sem medo.";
}

/** The sky over a place now. */
export function weather(place, rains, now) {
  const next = rains.find(([, to]) => to > now);
  if (!next) return `${PLACE[place]}: não chove mais.`;
  const [from, to] = next;
  return from <= now
    ? `${PLACE[place]}: chovendo por mais ${clock(to - now)}.`
    : `${PLACE[place]}: seco por mais ${clock(from - now)}.`;
}
/** Every rain of the match, which never changes. */
export const rainy = (rains) => `Chuvas: ${rains.map(([from, to]) => `${clock(from)} a ${clock(to)}`).join(", ")}.`;

const REFUSALS = {
  busy: "Agora não dá: espere chegar.",
  taken: "Não há abrigo vazio.",
  calm: "Não tem medo para curar.",
  over: "A partida acabou.",
};
/** Why an order was refused. `place` is where the walk would be. */
export const refusal = (why, place) => REFUSALS[why] ?? `Não dá para andar ${AT[place]} sem pegar chuva.`;

/** One thing that happened, or "" for what the player did and already knows. */
export function happened({ what, family, life, left }, name) {
  const who = name(family, life);
  if (what === "came") return `${who} chegou pela estrada.`;
  if (what === "healed") return `${who} perdeu o medo.`;
  if (what === "needed") return `${who} saiu do abrigo para cuidar do corpo.`;
  if (what === "died") return left ? `${who} morreu de velhice, ainda com medo.` : `${who} morreu de velhice, em paz.`;
  if (what === "born") return left ? `Nasceu ${who}, com ${clock(left)} de medo herdado.` : `Nasceu ${who}, sem medo.`;
  if (what === "lost") return `${who} morreu antes da hora.`;
  return "";
}

/** How one life went, and how it would have gone without the player. */
export function ending({ family, life, left, calm, sent, gift, alone, died, cause, peace }, name) {
  const elder = name(family, life - 1);
  const said = [];
  if (gift) said.push(`Recebeu de ${elder} ${clock(gift)} de calma já vivida.`);
  if (calm) said.push(`Viveu ${clock(calm)} de calma no abrigo.`);
  else if (!sent && !peace) said.push("Esperou, e a ajuda não chegou.");
  if (cause) said.push("Morreu antes da hora.");
  else if (peace) said.push(died === null ? "Terminou sem medo." : "Morreu em paz.");
  else if (died === null) said.push(`Ainda faltavam ${clock(left)}.`);
  else said.push(`Morreu com medo: faltavam ${clock(left)}, que ficaram para ${name(family, life + 1)}.`);
  const without = `Sem você: ${life > 1 ? "teria herdado" : "teria terminado com"} ${clock(alone)} de medo.`;
  return { said: said.join(" "), without };
}
```

- [ ] **Step 4: Ver o teste passar**

Run: `node site/test/village.mjs`
Expected: oito linhas `ok`.

- [ ] **Step 5: Escrever o teste da página**

Criar `site/test/village-page.mjs`:

```js
// The playable village in a real browser: a whole match with the buttons, on a phone. Needs playwright-core, which is not
// a dependency of this repository, and the folder that site/village/build.sh makes:
//   PLAYWRIGHT=/path/to/playwright-core/index.mjs node site/test/village-page.mjs build/village [folder for pictures]
import assert from "node:assert/strict";
import { join } from "node:path";

const [built, pictures] = process.argv.slice(2);
const { chromium } = await import(process.env.PLAYWRIGHT ?? "playwright-core");
const browser = await chromium.launch({ executablePath: process.env.CHROME });
const BASE = "https://village.test/";
const ok = (what) => console.log(`ok  ${what}`);

/** A page served from the folder itself. `missing`: a file that fails to load. */
async function open(path, { width = 390, height = 844, missing } = {}) {
  const context = await browser.newContext({
    viewport: { width, height },
    hasTouch: width < 720,
    isMobile: width < 720,
  });
  await context.route("**/*", (route) => {
    const file = new URL(route.request().url()).pathname.slice(1);
    return file === missing || file === "favicon.ico" ? route.abort() : route.fulfill({ path: join(built, file) });
  });
  const page = await context.newPage();
  page.setDefaultTimeout(10_000);
  page.errors = [];
  page.on("pageerror", (error) => page.errors.push(String(error)));
  await page.goto(BASE + path);
  return page;
}
const text = (page, selector) => page.locator(selector).textContent();
const picture = (page, name) => pictures && page.screenshot({ path: join(pictures, `${name}.png`), fullPage: true });
const wide = (page) => page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
/** Wait for a jump to end: the page is paused again, or the match is over. */
const landed = (page) =>
  page.waitForFunction(
    () => document.querySelector("#match").hidden || document.querySelector("#pause").textContent === "Continuar",
  );

{
  const page = await open("village/play.html?seed=7");
  await page.locator("#match").waitFor();
  assert.equal(await page.locator("#folk li").count(), 8, "four of the twelve come later");
  assert.ok((await wide(page)) <= 0, "nothing is wider than the phone");
  const before = await text(page, "#time");
  await page.waitForTimeout(600);
  assert.equal(await text(page, "#time"), before, "it waits for the player");
  await picture(page, "start");
  ok("it starts paused, and fits on a phone");

  const first = page.locator("#folk button[aria-disabled=false]").first();
  const label = await first.getAttribute("aria-label");
  const called = label.split(": ")[1];
  const row = page.locator("#folk li", { hasText: called });
  const button = row.locator("button");
  const last = page.locator("#folk button").last();
  const spot = [await button.boundingBox(), await last.boundingBox()];
  await button.dblclick();
  assert.deepEqual([await button.boundingBox(), await last.boundingBox()], spot, "no button moves");
  assert.match(await row.textContent(), /Indo para/);
  assert.match(await text(page, "#shelters"), /2 de 3/, "a double tap is one order");
  assert.match(await text(page, "#said"), /espere chegar/);
  ok("a double tap is one order, and the page says why the second did nothing");

  await page.locator("#pause").click();
  await page.waitForFunction((was) => document.querySelector("#time").textContent !== was, before);
  assert.ok(await button.evaluate((element) => element.isConnected), "the rows stay, and only their words change");
  await page.locator("#pause").click();
  const paused = await text(page, "#time");
  await page.waitForTimeout(400);
  assert.equal(await text(page, "#time"), paused);
  ok("the clock runs and stops");

  const hide = (hidden) =>
    page.evaluate((value) => {
      Object.defineProperty(document, "hidden", { configurable: true, value });
      document.dispatchEvent(new Event("visibilitychange"));
    }, hidden);
  await page.locator("#pause").click();
  await hide(true);
  assert.equal(await text(page, "#pause"), "Continuar");
  await hide(false);
  assert.equal(await text(page, "#pause"), "Continuar", "it does not run by itself when the player comes back");
  const left = await page.evaluate(() => {
    document.querySelector("#skip").click();
    Object.defineProperty(document, "hidden", { configurable: true, value: true });
    document.dispatchEvent(new Event("visibilitychange"));
    return document.querySelector("#time").textContent;
  });
  await page.waitForTimeout(300);
  assert.equal(await text(page, "#time"), left, "a jump stops too");
  await hide(false);
  ok("leaving the page pauses the match, even in the middle of a jump");

  // Whoever has the focus keeps it, or hands it to their row, when their button goes away.
  await button.focus();
  for (let jumps = 0; (await button.isVisible()) && jumps < 60; jumps++) {
    await page.evaluate(() => document.querySelector("#skip").dispatchEvent(new MouseEvent("click")));
    await landed(page);
  }
  assert.equal(await page.evaluate(() => document.activeElement.closest("li") !== null), true);
  ok("the focus is not lost when a button goes away");

  // The rest of the match, as someone in a hurry: whoever can go, goes.
  const able = page.locator('#folk button[aria-disabled=false][aria-label^="Levar"]');
  for (let jumps = 0; await page.locator("#match").isVisible(); jumps++) {
    assert.ok(jumps < 80, "the match ends");
    while (await able.count()) await able.first().click();
    if (jumps === 3) await picture(page, "middle");
    await page.locator("#skip").click();
    await landed(page);
  }
  assert.match(await text(page, "#score"), /^\d+ de 16 vidas terminaram em paz$/);
  assert.equal(await page.locator("#lives li").count(), 16);
  assert.equal(await page.evaluate(() => document.activeElement.id), "score");
  assert.ok((await wide(page)) <= 0);
  await picture(page, "end");
  ok("a whole match can be played with the buttons, and every life is told");

  await page.locator("#copy").click();
  await page.waitForFunction(() => document.querySelector("#copied").textContent !== "");
  await page.locator("#same").click();
  await page.locator("#match").waitFor();
  assert.match(await text(page, "#time"), /^0:00/);
  assert.equal(await page.locator("#folk li").count(), 8);
  ok("the record can be copied, and the same village opens again");
  assert.deepEqual(page.errors, []);
}

{
  // A seed that is not one opens another village, and a phone six times slower than this computer still answers.
  const page = await open("village/play.html?seed=-3");
  await page.locator("#match").waitFor();
  const phone = await page.context().newCDPSession(page);
  await phone.send("Emulation.setCPUThrottlingRate", { rate: 6 });
  await page.evaluate(() => {
    let last = performance.now();
    window.longest = 0;
    requestAnimationFrame(function watch(now) {
      window.longest = Math.max(window.longest, now - last);
      last = now;
      requestAnimationFrame(watch);
    });
  });
  await page.locator("#skip").click();
  await landed(page);
  const longest = await page.evaluate(() => window.longest);
  assert.ok(longest < 200, `the page stops for ${Math.round(longest)} ms`);
  assert.deepEqual(page.errors, []);
  ok("a jump does not freeze a slow phone");
}

{
  const page = await open("village/play.html", { missing: "assets/soul.js" });
  await page.locator("#retry").waitFor();
  assert.match(await text(page, "#wait-text"), /não carregou/);
  ok("if the soul does not load, the page says so and offers another try");
}

await browser.close();
```

- [ ] **Step 6: Escrever a montagem**

Criar `site/village/build.sh`:

```bash
#!/usr/bin/env bash
# Put the playable village in a folder of its own, ready for any web server: site/village/build.sh [output folder].
# It is not part of the public site. Needs Gleam and Node.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
out=${1:-build/village}
mkdir -p "$out/assets" "$out/village"
cp site/village/play.html site/village/play.css site/village/play.js site/village/words.js "$out/village/"
cp -r site/assets/village site/assets/game site/assets/places.js "$out/assets/"
site/live/bundle.sh soul "$out/assets/soul.js"
```

Aplicar com `git apply`:

```diff
diff --git a/Makefile b/Makefile
index 6e727ed..a7610fd 100644
--- a/Makefile
+++ b/Makefile
@@ -1,7 +1,7 @@
 # VIVA Makefile - Sentient Digital Life
 # =====================================
 
-.PHONY: all build nif test clean run dev epic bench serve format lint check docs deps help site stop glands-cpu jolt native-inheritance
+.PHONY: all build nif test clean run dev epic bench serve format lint check docs deps help site village stop glands-cpu jolt native-inheritance
 
 # Colors
 GREEN  := \033[0;32m
@@ -173,6 +173,12 @@ site: docs
 	@echo "$(CYAN)[SITE]$(RESET) Assembling dist/..."
 	@site/build.sh dist
 
+## Build the playable village in build/village/ and open it on http://127.0.0.1:8130/village/play.html
+village:
+	@site/village/build.sh build/village
+	@echo "$(GREEN)[VILLAGE]$(RESET) http://127.0.0.1:8130/village/play.html (Ctrl+C stops it)"
+	@python3 -m http.server 8130 --bind 127.0.0.1 --directory build/village
+
 # =============================================================================
 # CLEAN
 # =============================================================================
```

- [ ] **Step 7: Ver o teste da página falhar**

```bash
chmod +x site/village/build.sh
site/village/build.sh build/village
```

Expected: FAIL, `cp` não acha `site/village/play.html`.

- [ ] **Step 8: Escrever a página**

Criar `site/village/play.html`:

```html
<!doctype html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="robots" content="noindex">
  <title>Vilarejo, versão de teste</title>
  <link rel="stylesheet" href="play.css">
  <script type="module" src="play.js"></script>
</head>
<body>
  <main>
    <h1>Vilarejo</h1>
    <section id="wait" aria-live="polite">
      <p id="wait-text">Preparando o vilarejo…</p>
      <button type="button" id="retry" hidden>Tentar de novo</button>
    </section>

    <section id="match" hidden>
      <p>Uma tempestade passou, e cada um ficou com medo do lugar onde apanhou. O medo só passa vivendo calma naquele lugar,
        embaixo de um abrigo. Não dá tempo de ajudar todos. Quem morre de velhice deixa para o herdeiro a calma que faltava.</p>
      <div id="bar">
        <p><strong id="time"></strong> <span id="road"></span> <span id="shelters"></span></p>
        <div class="buttons">
          <button type="button" id="pause"></button>
          <button type="button" id="skip">Pular até algo acontecer</button>
        </div>
        <p id="said" role="status"></p>
      </div>
      <ul id="sky" aria-label="Previsão de chuva"></ul>
      <ul id="folk" aria-label="Moradores"></ul>
    </section>

    <section id="end" hidden>
      <h2 id="score" tabindex="-1"></h2>
      <ul id="lives" aria-label="O que cada um lembra"></ul>
      <div class="buttons">
        <button type="button" id="other">Outro vilarejo</button>
        <button type="button" id="same">O mesmo vilarejo</button>
        <button type="button" id="copy">Copiar a partida</button>
      </div>
      <p id="copied" role="status"></p>
    </section>
  </main>
</body>
</html>
```

Criar `site/village/play.css`:

```css
:root {
  color-scheme: light dark;
  font:
    1rem / 1.5 system-ui,
    sans-serif;
}
body {
  margin: 0;
}
main {
  max-width: 46rem;
  margin: 0 auto;
  padding: 1rem;
}
ul {
  margin: 0 0 1rem;
  padding: 0;
  list-style: none;
}
button {
  min-height: 44px;
  padding: 0 1rem;
  font: inherit;
}
button[aria-disabled="true"] {
  opacity: 0.55;
}
:focus-visible {
  outline: 3px solid CanvasText;
  outline-offset: 2px;
}
p {
  margin: 0 0 1rem;
}
.buttons {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem 1rem;
}
/* It follows the scroll, so the answer to a tap on the last row is on the screen too. Everything above the rows, and
   every row, keeps its height when the words change: a button never moves from under a finger. */
#bar {
  position: sticky;
  top: 0;
  padding: 0.5rem 0;
  background: Canvas;
}
#bar p {
  margin: 0;
}
#bar .buttons {
  margin-bottom: 0.5rem;
}
#said {
  height: 3em;
  overflow-y: auto;
}
#sky li {
  margin-bottom: 0.5rem;
}
#sky p {
  margin: 0;
}
#folk li {
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 0 1rem;
  align-items: center;
  padding: 0.5rem 0;
  border-top: 1px solid color-mix(in srgb, CanvasText 25%, Canvas);
}
#folk button {
  min-width: 10.5rem;
}
#folk p,
#lives p {
  margin: 0;
}
#lives li {
  padding: 0.5rem 0;
}
@media (max-width: 40rem) {
  #bar > p:first-child {
    height: 3em;
  }
  #said {
    height: 4.5em;
  }
  #folk li {
    grid-template-columns: 1fr;
  }
  #folk p + p {
    height: 3em;
  }
}
```

Criar `site/village/play.js`:

```js
// The playable page without pictures: text, buttons and a clock. The rules are in site/assets/village/, the words in
// words.js. `?seed=7` opens the village number 7.
import { clock as frames, NORMAL } from "../assets/game/pace.js";
import { BRAMBLES, THORNS } from "../assets/places.js";
import { LENGTH } from "../assets/village/rules.js";
import { story } from "../assets/village/story.js";
import { begin } from "../assets/village/village.js";
import { clock, ending, happened, naming, rainy, refusal, status, weather } from "./words.js";

const $ = (id) => document.getElementById(id);
const MOST = 999_999;
/** Time a jump may take from each frame, so that the page still answers on a slow phone. */
const SLICE = 12;

let soul;
let match;
let name;
let mode = "paused"; // "paused", "running" or "skipping"
let owed = 0;
let told = 0;
const rows = new Map();
const tick = frames();

const show = (id) => {
  for (const section of ["wait", "match", "end"]) $(section).hidden = section !== id;
};
const write = (element, text) => {
  if (element.textContent !== text) element.textContent = text;
};

function failed(error) {
  console.error(error);
  show("wait");
  write($("wait-text"), "O vilarejo não carregou.");
  $("retry").hidden = false;
}

function start(seed) {
  show("wait");
  write($("wait-text"), "Preparando o vilarejo…");
  // Two frames, so the message is on the screen before the page gets busy with the past of twelve people.
  requestAnimationFrame(() =>
    requestAnimationFrame(() => {
      try {
        match = begin(soul, seed);
      } catch (error) {
        return failed(error);
      }
      name = naming(seed);
      told = match.facts.length;
      owed = 0;
      mode = "paused";
      rows.clear();
      $("folk").replaceChildren();
      $("sky").replaceChildren(...[THORNS, BRAMBLES].map((place) => forecast(match.view.sky[place])));
      write($("said"), "O jogo está em pausa. Escolha quem vai primeiro para os três abrigos.");
      show("match");
      draw();
    }),
  );
}

/** One place: the sky now, which changes, and all its rains, which don't. */
function forecast(rains) {
  const item = document.createElement("li");
  const all = document.createElement("p");
  all.textContent = rainy(rains);
  item.append(document.createElement("p"), all);
  return item;
}

function row(family) {
  const item = document.createElement("li");
  const words = document.createElement("div");
  const [who, how] = [document.createElement("p"), document.createElement("p")];
  const button = document.createElement("button");
  button.type = "button";
  button.addEventListener("click", () => act(family));
  words.append(who, how);
  item.append(words, button);
  item.tabIndex = -1;
  $("folk").append(item);
  return { item, who, how, button };
}

/** The button of a dweller does the one thing that makes sense now, or says why it can't. */
function act(family) {
  const { dwellers, shelters } = match.view;
  const who = dwellers.find((dweller) => dweller.family === family);
  const leaving = who.state === "inside";
  const { ok, why } = leaving ? match.order("leave", family) : match.order("shelter", family, shelters.indexOf(null));
  const called = name(family, who.life);
  if (!ok) write($("said"), `${called}: ${refusal(why, who.goal ?? who.fears?.place)}`);
  else write($("said"), leaving ? `${called} está voltando.` : `${called} foi para o abrigo.`);
  draw();
}

function draw() {
  const { now, sky, coming, shelters, dwellers } = match.view;
  write($("time"), `${clock(now)} de ${clock(LENGTH)}`);
  write($("road"), `Na estrada: ${coming || "ninguém"}.`);
  write($("pause"), mode === "paused" ? "Continuar" : "Pausar");
  $("skip").setAttribute("aria-disabled", String(mode === "skipping"));
  for (const [i, place] of [THORNS, BRAMBLES].entries())
    write($("sky").children[i].firstElementChild, weather(place, sky[place], now));
  const empty = shelters.filter((family) => family === null).length;
  write($("shelters"), `Abrigos vazios: ${empty} de ${shelters.length}.`);
  for (const who of dwellers) {
    if (!rows.has(who.family)) rows.set(who.family, row(who.family));
    const { item, who: title, how, button } = rows.get(who.family);
    const called = name(who.family, who.life);
    write(title, who.old === null ? called : `${called}: tem mais ${clock(who.old)} de vida`);
    write(how, status(who));
    const leaves = who.state === "inside";
    const idle = who.state === "dead" || (!who.fears && !leaves);
    if (idle && document.activeElement === button) item.focus();
    button.hidden = idle;
    write(button, leaves ? "Chamar de volta" : who.state === "home" ? "Levar ao abrigo" : "A caminho");
    button.setAttribute("aria-label", `${button.textContent}: ${called}`);
    button.setAttribute("aria-disabled", String(!who.ready || (who.state === "home" && !empty)));
  }
}

/** What happened since the last time, in words. */
function tell() {
  const lines = match.facts.slice(told).map((fact) => happened(fact, name));
  told = match.facts.length;
  return lines.filter(Boolean);
}

function frame(time) {
  requestAnimationFrame(frame);
  const passed = tick(time);
  if (passed === null || !match || mode === "paused") return;
  let stops = [];
  if (mode === "running") {
    owed += passed * NORMAL;
    for (; owed >= 1; owed--) stops = [...stops, ...match.second()];
  } else {
    const until = performance.now() + SLICE;
    while (!stops.length && performance.now() < until) stops = match.skip(5);
    if (stops.length) mode = "paused";
  }
  const lines = tell();
  if (stops.includes("dry")) lines.push("Parou de chover, e há abrigo vazio.");
  if (lines.length) write($("said"), lines.join(" "));
  else if (mode === "paused") write($("said"), "Abriu uma vaga no abrigo.");
  if (match.view.over) finish();
  else draw();
}

function finish() {
  mode = "paused";
  const { peace, of, lives } = story(match.facts, match.view);
  write($("score"), `${peace} de ${of} vidas terminaram em paz`);
  $("lives").replaceChildren(
    ...lives.map((life) => {
      const item = document.createElement("li");
      const { said, without } = ending(life, name);
      const title = document.createElement("strong");
      title.textContent = name(life.family, life.life);
      const [first, second] = [document.createElement("p"), document.createElement("p")];
      first.append(title, ` ${said}`);
      second.textContent = without;
      item.append(first, second);
      return item;
    }),
  );
  write($("copied"), "");
  show("end");
  $("score").focus();
}

const pause = () => {
  mode = "paused";
  if (match && !match.view.over) draw();
};
$("pause").addEventListener("click", () => {
  mode = mode === "paused" ? "running" : "paused";
  draw();
});
$("skip").addEventListener("click", () => {
  if (mode !== "skipping") owed = 0;
  mode = "skipping";
  draw();
});
document.addEventListener("visibilitychange", () => document.hidden && pause());
const another = () => 1 + Math.floor(Math.random() * MOST);
$("other").addEventListener("click", () => start(another()));
$("same").addEventListener("click", () => start(match.view.seed));
$("copy").addEventListener("click", async () => {
  const text = JSON.stringify(match.record());
  const done = await navigator.clipboard?.writeText(text).then(
    () => true,
    () => false,
  );
  write($("copied"), done ? "Partida copiada. Cole numa mensagem para mandar." : text);
});
$("retry").addEventListener("click", () => location.reload());

try {
  soul = await import("../assets/soul.js");
  const asked = Number(new URLSearchParams(location.search).get("seed"));
  start(Number.isInteger(asked) && asked >= 1 && asked <= MOST ? asked : another());
  requestAnimationFrame(frame);
} catch (error) {
  failed(error);
}
```

- [ ] **Step 9: Ver o teste da página passar**

```bash
site/village/build.sh build/village
export PLAYWRIGHT=~/.cache/agents/2026-12-31-viva-game-performance/playwright-core/index.mjs CHROME=/usr/bin/google-chrome-stable
node site/test/village-page.mjs build/village
```

Expected: nove linhas `ok`. Se a pasta do playwright-core já tiver sido limpa, baixe outra com
`npm pack playwright-core` numa pasta nova em `~/.cache/agents/` e aponte `PLAYWRIGHT` para o `index.mjs` dela.

- [ ] **Step 10: Documentar**

Aplicar com `git apply`:

```diff
diff --git a/AGENTS.md b/AGENTS.md
index 7227eb1..d72b67a 100644
--- a/AGENTS.md
+++ b/AGENTS.md
@@ -195,6 +195,9 @@ site/                 public site (GitHub Pages); build.sh assembles it. home.ht
   it). After changing what the home page shows (`home.js`, `home.css`, `site/assets/home` or `home.html`), run
   `site/test/page.mjs` too; CI does not, because it needs a browser. The sheets of the home page are loaded in order, and
   each one changes the ones before it: a rule goes in the sheet of its screen or mode.
+- The village (`site/assets/village`, played with `make village`) follows `specs/2027-01-01-village-logic.md`. After
+  changing it or `site/live`, run `node site/test/village.mjs` (CI runs it), and raise `VERSION` in `rules.js` when a rule
+  changes. `site/village` is a text page for trying the rules, not part of the public site.
 - `docs/assets/*.svg` are generated: edit `site/art.py`, `site/art-text.json` or `site/assets/sprites.js` and run
   `site/art.py`.
 - A new doc needs a shelf in `site/shelves.json`, or the site build fails. Docs about the old Elixir code go on `elixir`
diff --git a/site/README.md b/site/README.md
index ca3d68a..12c67e6 100644
--- a/site/README.md
+++ b/site/README.md
@@ -12,15 +12,17 @@ every push to `master` deploys it.
 | `assets/world.js` | draws one frame of the picture |
 | `assets/home.css`, `assets/home/*.css` | how it looks, and the order matters: each sheet changes the ones before it. `home.css` has her and the panel on a large screen, then `text.css` the text under her, `narrow.css` smaller windows and phones, `play.css` game mode, `compact.css` the layout of a phone, `play-compact.css` both |
 | `assets/game/` | the rules of the game on the home page, with no screen in them. Only `life.js` can reach her |
+| `assets/village/` | the rules of the village, a game in the making, with no screen in them: `rules.js` every number, `luck.js` and `sky.js` what the seed decides, `past.js` what each one lived before, `fear.js` how much calm is missing, `village.js` the match, `story.js` how each life went |
+| `village/` | a page of text and buttons to play the village. It is not part of the public site: `make village` builds and serves it |
 | `assets/places.js`, `assets/screen.js` | what each place does, and what kind of screen this is. The rest of the JavaScript asks them |
 | `reader.html`, `assets/reader.js` | opens any Markdown file of `docs/` and `experiments/` |
 | `shelves.json`, `legacy-paths.json` | the order of the docs, and where old addresses point now |
 | `assets/sprites.js` | every drawing, as rows of letters. The canvas, the icons and the README pictures all read it |
 | `art.py`, `art-text.json` | draws the pictures in `docs/assets/`, in each language |
-| `live/` | Gleam: the soul and the experiments, compiled to JavaScript |
+| `live/` | Gleam: the soul and the experiments, compiled to JavaScript. `bundle.sh` makes one file of each for the browser |
 | `kernel/` | the same step in Rust, compiled to WebAssembly |
 | `assets/live/` | JavaScript: the living figures and the field on the home page, which run `live/` and `kernel/` |
-| `test/` | the tests of the home page: `game.mjs` for the rules, `page.mjs` for the page in a browser |
+| `test/` | the tests: `game.mjs` for the rules of the home page and `page.mjs` for the page in a browser, `village.mjs` and `village-page.mjs` for the village |
 
 ## Tests
 
@@ -33,6 +35,10 @@ is a template. CI runs the check.
 - `PLAYWRIGHT=/path/to/playwright-core/index.mjs node site/test/page.mjs dist`: the built page in Chromium, on large
   screens, phones and in game mode. CI does not run it, so run it after changing `home.js`, `home.css`, `home/` or
   `home.html`.
+- `node site/test/village.mjs`, after `gleam build` in `site/live`: whole matches of the village, by careful and careless
+  players. CI runs it.
+- `PLAYWRIGHT=/path/to/playwright-core/index.mjs node site/test/village-page.mjs build/village`: a whole match with the
+  buttons, after `site/village/build.sh`. CI does not run it.
 - `node site/kernel/test/parity.mjs`: the kernel against Gleam. See "Numbers must match".
 
 ## Every page has three languages
```

- [ ] **Step 11: Conferir tudo, com o Gleam da CI**

```bash
mise exec gleam@1.20.0 -- make lint
node site/test/game.mjs
rm -rf dist && gleam docs build && site/build.sh dist && ls dist/assets/soul.js dist/assets/lab.js
```

Expected: nenhum erro, e o site público continua montando. `dist/` é ignorado pelo git; antes de apagar, confira que ela só tem o
site montado. As regras do vilarejo são copiadas junto com `site/assets/`, mas nenhuma página pública as usa.

- [ ] **Step 12: Commit**

```bash
git add site Makefile AGENTS.md
git commit -m "feat(village): a page of text and buttons to play the rules" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

## Depois do plano

Jogar uma partida inteira à mão com `make village`, e num celular de verdade. Depois, 3 a 5 pessoas jogam e respondem às cinco
perguntas da especificação. Só então vêm os gráficos.
