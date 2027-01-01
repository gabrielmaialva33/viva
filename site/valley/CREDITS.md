# Where the things of the valley come from

| What | How it was made | License |
|---|---|---|
| The islands (`assets/valley/map.js`, `ground.js`) | Written by hand for VIVA. Each one comes from its seed, in the browser | the license of VIVA |
| `art.png`, `relief.png` | 3D models written as code in `art/models.py` (with GPT 6.3 Astra), rendered with Blender and reduced to pixels by `art/pack.py` | the license of VIVA |
| The seven pieces of the score (`score/*.ogg`) | The notes were written for VIVA by a script, and played on a local computer with ACE-Step 1.5 (`ace_step_1.5_turbo_aio`), then levelled and made into loops with ffmpeg | the model is MIT |
| Light, water and sky (`light.js`), small life (`life.js`) | Written for VIVA. They run in the browser | the license of VIVA |
| Voices, sounds of the hand, weather and mix (`voice.js`, `hand.js`, `score.js`, `mixer.js`, `sound.js`) | Made by the browser while it plays. No files, nothing of other games, and nobody's real voice | the license of VIVA |
| The seed people | The sprites of the site (`assets/sprites.js`) | the license of VIVA |

What the model was asked for, at 84 BPM and with no voices:

- `ground.ogg` (D major): "solo fingerpicked nylon string guitar with a soft warm upright double bass, cozy, close microphone, wooden, tender, sunny, slow, organic acoustic recording"
- `kalimba.ogg` (D major): "solo kalimba melody with soft wooden marimba, a few seeds shaken in a shell, close microphone, tiny, playful, warm, organic acoustic recording"
- `flute.ogg` (D major): "solo wooden flute, long soft breathy notes, air and breath, close microphone, gentle, hopeful, lonely meadow, organic acoustic recording"
- `night.ogg` (D major): "slow music box and felt kalimba, far apart notes, very soft warm pad of bowed glass, starry night, lullaby, sleepy, organic, quiet"
- `dread.ogg` (D minor): "dark ambient, low bowed double bass drone, creaking wood, sparse detuned kalimba notes, cold breath, fear, emptiness, hiding, quiet tension, organic"
- `crow.ogg` (D minor): "dark stalking hunt, low bowed cello ostinato, soft skin frame drum, wooden clicks, breathy low flute, a predator circling above, tense, primal, organic"
- `lament.ogg` (D minor): "slow funeral lament, solo nylon string guitar and low wooden flute, mourning, grief, tender, fragile, empty space, organic acoustic recording"
