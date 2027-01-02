# The site

<https://gabrielmaialva33.github.io/viva/> is static and GitHub Pages serves it. `site/build.sh dist` assembles it, and
every push to `master` deploys it.

| Path | What's there |
|:--|:--|
| `build.sh`, `assemble.py` | put the site together. `assemble.py` writes the home pages, the docs index and the sitemap |
| `home.html`, `text/<lang>.json` | the home page and its words |
| `assets/home.js` | the home page: one life, and what each control does |
| `assets/home/` | what that page shows: `scene.js` the picture and its frames, `panel.js` what is written under it, `sentences.js` the words, `voice.js` the warnings and what is read aloud, `layout.js` and `reserve.js` the sizes, `mode.js` game mode |
| `assets/world.js` | draws one frame of the picture |
| `assets/home.css`, `assets/home/*.css` | how it looks, and the order matters: each sheet changes the ones before it. `home.css` has her and the panel on a large screen, then `band.css` the way to the valley, over everything, `text.css` the text under her, `narrow.css` smaller windows and phones, `play.css` game mode, `compact.css` the layout of a phone, `play-compact.css` both |
| `assets/game/` | the rules of the game on the home page, with no screen in them. Only `life.js` can reach her |
| `assets/village/` | the rules of the village, a game in the making, with no screen in them: `rules.js` every number, `luck.js` and `sky.js` what the seed decides, `cast.js` who is who, `past.js` what each one lived before, `fear.js` how much calm is missing, `village.js` the match, `ahead.js` what a shelter would give someone, `mood.js` how they feel in one word, `story.js` how each life went |
| `assets/valley/`, `valley/` | the valley, a game on an island where the player is a god, at `/valley/`: its rules, with no screen in them, and its page. `valley/README.md` says how it is made and `valley/CREDITS.md` where the art and the music come from |
| `village/` | a page of text and buttons to play the village. It is not part of the public site: `make village` builds and serves it |
| `assets/places.js`, `assets/screen.js` | what each place does, and what kind of screen this is. The rest of the JavaScript asks them |
| `reader.html`, `assets/reader.js` | opens any Markdown file of `docs/` and `experiments/` |
| `shelves.json`, `legacy-paths.json` | the order of the docs, and where old addresses point now |
| `assets/sprites.js` | every drawing, as rows of letters. The canvas, the icons and the README pictures all read it |
| `art.py`, `art-text.json` | draws the pictures in `docs/assets/`, in each language |
| `live/` | Gleam: the soul and the experiments, compiled to JavaScript. `bundle.sh` makes one file of each for the browser |
| `kernel/` | the same step in Rust, compiled to WebAssembly |
| `assets/live/` | JavaScript: the living figures and the field on the home page, which run `live/` and `kernel/` |
| `test/` | the tests: `game.mjs` for the rules of the home page and `page.mjs` for the page in a browser, `village.mjs`, `village-matches.mjs` and `village-page.mjs` for the village |

## Tests

`make lint` checks the format of the Gleam code and, with Biome, the format and the lint of the JavaScript, CSS and JSON
here; `make format` fixes them. The version and the rules are in `biome.json`. Biome skips the HTML, because `home.html`
is a template. CI runs the check.

- `node site/test/game.mjs`, after `gleam build` in `site/live`: the game never touches her, its clock and its warnings
  keep their promises, and the words agree in the three languages. CI runs it, and a deploy stops if it fails.
- `PLAYWRIGHT=/path/to/playwright-core/index.mjs node site/test/page.mjs dist`: the built page in Chromium, on large
  screens, phones and in game mode. CI does not run it, so run it after changing `home.js`, `home.css`, `home/` or
  `home.html`.
- `node site/test/village.mjs` and `node site/test/village-matches.mjs`, after `gleam build` in `site/live`: each rule of
  the village, and then whole matches by careful and careless players, which say if the game is still balanced. CI runs
  both.
- `PLAYWRIGHT=/path/to/playwright-core/index.mjs node site/test/village-page.mjs build/village`: the page on
  phones, with large text, with the keyboard and for a whole match, after `site/village/build.sh`. CI does not run it.
- `node site/kernel/test/parity.mjs`: the kernel against Gleam. See "Numbers must match".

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
