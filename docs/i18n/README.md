# Translations

English in `docs/` is canonical. Each language mirrors its paths: `docs/research/whitepaper.md` is translated in
`docs/i18n/<language>/research/whitepaper.md`. The exception is `docs/i18n/<language>/README.md`, which translates the
`README.md` at the root of the repository. `docs/README.md` is a copy of that file with its links adjusted. Translated
images are in `docs/i18n/<language>/assets/`. Reports in `experiments/` are translated in
`docs/i18n/<language>/experiments/`.

The site build stops if a page is missing in any language.

[`revisions.csv`](revisions.csv) records which revision of the original each translation follows:

| Column | Meaning |
|---|---|
| `original_revision` | Last commit that changed the English text when the translation was last changed |
| `original_latest` | Last commit that changed the English text |
| `translation_revision` | Last commit that changed the translation |
| `status` | `current`, `outdated`, `english-derived` (the translation was written first) or `no-english-original` |

The first version was inferred from git history on 2026-12-31, ignoring pure renames. `current` means that the
original has not changed since, not that a person compared the two texts. The commit that created this folder moved
every file and only changed links, summaries and paths, so it does not count as a revision.

After translating, set `original_revision` and `original_latest` to the output of
`git log -1 --format=%h -- docs/<path>`. A translation is outdated when that command gives a newer commit that
changed the text.
