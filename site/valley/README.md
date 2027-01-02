# The valley

Demo 0.0.1, at <https://gabrielmaialva33.github.io/viva/valley/>. In Portuguese, for adults: it is cute and violent.

A garden on a floating island, and seeds who live in it. Each one has a real soul: `soul.advance`, compiled from Gleam to
JavaScript. You can build, move the clouds, comfort, burn, drown and crush. You can't want for them. What they saw you do
changes what they think of you, and a second valley with the same luck goes on without you, so you can compare.

`?seed=53` opens another island. The same seed gives the same island and the same luck. A game is kept in the browser
(IndexedDB), and nothing leaves the device.

## The rules of the world

1. Everything is made of what the valley gives: shell, leaf, stem, stone, mud. No iron, no nails.
2. Everything is at their height. They have no arms: they push, roll, hop and carry things on their heads.
3. Fire is danger, never comfort. Light comes from plants that glow and stones that kept the sun.
4. Everything has a use, and you can see someone using it.
5. Nothing on the screen pretends a feeling that the soul did not give. What they think of you is a memory of what you did,
   not a feeling.

## Where things are

| Path | What's there |
|:--|:--|
| `../assets/valley/` | the rules, with no screen in them. Every number is in `rules.js`, and every draw of luck comes from the seed. `song.js` and `verses.js` are what they learn to sing and say |
| `../assets/village/` | what the valley takes from the village: who is who, their past, fear, luck and mood |
| `index.html`, `valley.css`, `play.js` | the page and what each control does |
| `words.js`, `names.js`, `report.js`, `icons.js` | sentences, names, the yearly report and icons |
| `hearts.js` | what the god knows of each one: the list with everybody, and the meters of one |
| `story.js`, `chronicle.js`, `drama.js` | what they do to each other: the news and the goal, the chronicle with its causes, and the scenes |
| `scenes.js`, `crowd.js` | the great stories on the stage: when the camera goes to see one, and the crowd that it finds there |
| `follow.js` | the three vivas that the player goes along with: a star, news of them, and who comes after them |
| `sound.js`, `hand.js`, `voice.js`, `choir.js`, `score.js`, `mixer.js`, `score/` | the sound: what happens and what the hand does, the voice of each seed, the songs they make up, the music, and how loud each one is |
| `genesis.js` | the film at the beginning and the last image |
| `stage.js`, `camera.js`, `light.js`, `pen.js`, `effects.js` | the picture: what goes where, the camera, the light and what bursts or burns |
| `ground.js`, `sheet.js`, `life.js` | the island, the sprite sheets and the small animals |
| `seeds.js`, `face.js`, `coat.js`, `pose.js` | the seeds: how they are drawn, what their faces show, what their genes add, and how they move |
| `keep.js`, `device.js`, `parcel.js` | the browser: three copies of each game, one tab that plays, no connection, and a valley as a file for another device |
| `app.webmanifest` | the game on the home screen of a phone |
| `art.png`, `relief.png`, `art.js`, `2x/`, `3x/` | the baked sprites, in three sizes: colour, the relief that the light reads, and where each one is |
| `art/` | the 3D models as code, and the script that turns them into pixels |

## Build and test

- `make site` builds the whole site, with the valley at `dist/valley/`.
- `site/valley/build.sh` puts only the valley in `build/valley/`, in seconds. Then
  `python3 -m http.server 8131 --bind 127.0.0.1 --directory build/valley` and open `/valley/`.
- `node --test` with the files that `ci.yml` names, after `gleam build` in `site/live`, tests the rules.
- `PLAYWRIGHT=/path/to/playwright-core/index.mjs node site/test/valley-page.mjs dist` tests the built page in Chrome. CI does not
  run it.

Raise `VERSION` in `rules.js` when a rule changes: it decides which saved games can still be opened.

## Bake the art

The sprites are committed, so this is only for who changes a model. It needs Blender 5 and `uv`:

```bash
site/valley/art/build.sh                       # all of them, in the normal size
VALLEY_DENSITY=2 site/valley/art/build.sh      # and then 3: the finer ones
site/valley/art/build.sh apple mill            # only some: the others come from the last run
```

Where everything comes from is in [CREDITS.md](CREDITS.md).
