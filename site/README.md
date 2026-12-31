# The site

<https://gabrielmaialva33.github.io/viva/> is static and GitHub Pages serves it. `site/build.sh dist` assembles it, and
every push to `master` deploys it.

| Path | What's there |
|:--|:--|
| `home.html`, `text/<lang>.json` | the home page and its words |
| `reader.html`, `assets/reader.js` | opens any Markdown file of `docs/` and `experiments/` |
| `assets/sprites.js` | every drawing, as rows of letters. The canvas, the icons and the README pictures all read it |
| `art.py`, `art-text.json` | draws the pictures in `docs/assets/`, in each language |
| `live/` | the soul and the experiments, compiled from Gleam to JavaScript |
| `kernel/` | the same step in Rust, compiled to WebAssembly |
| `assets/live/` | the living figures and the field on the home page |

## Every page has three languages

A doc in `docs/x.md` is translated in `docs/i18n/<lang>/x.md`, and `experiments/x.md` in
`docs/i18n/<lang>/experiments/x.md`. The build stops if a translation is missing.

## Give an experiment a living figure

1. Describe it in `experiments/<name>/live.json`: the kind of figure, the arms, the published CSV and the words in
   each language. Copy the closest one.
2. Put `<!-- live: <name> -->` in `report.md` and in its translations, where the figure should appear. GitHub shows
   nothing there.
3. Cut the protocol into jobs in `live/src/viva_lab.gleam`: one function that runs a job and one that turns the
   results into the lines of the CSV. The protocol itself stays in `src/viva/experiments/`.
4. Register the job in `assets/live/worker.js`, `csv.js` and the plans of `reproduce.js`.

There are two kinds of figure. `twins` compares copies of her with the same random numbers. `field` shows crowds that
differ in one thing, in the same four places. A new kind is one function in `assets/live/`, added to `figure.js`.

The text of a report has to make sense without the figure.

## Numbers must match

The button "Run the whole experiment here" repeats the published experiment and compares it with the CSV line by line.
That only works if the browser does the same arithmetic as Erlang:

- `viva_math` draws the same random numbers on both.
- The Rust kernel must give the same bits as the Gleam build. After changing `soul`, `memory`, `embodied` or the
  protocol, change `kernel/` too and run `node site/kernel/test/parity.mjs`. CI runs it.

The figures ask for their jobs through `client()` in `assets/live/pool.js`, so one can cancel its own without touching
the others. Crowds live in `crowd-worker.js`. Neither does its arithmetic on the page itself.

## Drawing

One art pixel is a whole number of screen pixels, everywhere. Colours come from `sprites.js` and `site.css`. Things move
in steps, and nothing moves by itself when the visitor asks for less motion.

`how`, `life` and `healing` have a second version, `<name>-narrow.svg`, 352 pixels wide. The site shows it under 720
pixels, because the letters of the wide one get too small. GitHub always shows the wide one.
