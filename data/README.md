# Data

The benchmark's clean inputs, one folder per tier. Git sees one tier.

```text
data/
|-- README.md    this page
|-- public/      tracked, the one tier git sees
|-- private/     ignored
|-- personal/    ignored
`-- <tier>/      any other tier, ignored until a rule in .gitignore says otherwise
```

The private tier holds the paid test split, the project's own copy of the calibration data, and the paid and surprise profiles. Only the public tier may not hold a calibration/ folder: the private tier, and any future partner or custom tier, may carry its own. The personal tier holds reader 1's own scrubbed sessions and personal profile.

The hand-written test data under `tests/data/` is no tier and stays tracked.

Inside a tier, every child is optional, and calibration/ is never in the public tier:

```text
data/<tier>/
|-- sources/<source>/
|   |-- source.yaml               setting, family, upstream url, license
|   |-- LICENSE.md
|   |-- sessions/<id>.jsonl       one whole session, byte for byte, hash-named
|   |-- sessions.jsonl             one line per session: upstream id, model, counts
|   `-- trajectories/<id>.yaml    a task's pointer: session, haystack, queries
|-- releases/<name>.yaml
|-- profiles/<kind>/<name>.yaml
`-- calibration/                  never in the public tier
```

A whole session stays untouched on disk, stored once whatever its role and byte for byte, line endings included, under the first 12 hex digits of its sha256.

A pointer names it as `<source>/<id>`, so a reference is unambiguous across the sources of one tier, and the pointer file is stored byte for byte too, since a release pins its sha256.

A query, and each fact of its rubric, names its author: the dataset, a human, or one model with its reasoning effort. A model's text carries the score that kept it, and the dataset's or a human's carries no score key.

A trajectory with a model-drafted text carries the pipeline's drafting record once, and one without carries no drafting key. The record holds the drafters, the decision model that scored each candidate, the embedding model that de-duplicated them, and the two thresholds, and every model author is one of its drafters, every score at or above its score threshold.

The tail slice, the stacking (the pointer's haystack entries in order, then random eligible sessions of the same family), the truncation and the rule injection happen at run time.

Two checks keep the other tiers out of git:

- **Before each commit:** the hook `.githooks/pre-commit`, which `bun run bootstrap` installs and whose logic is `.githooks/pre-commit.mts` run by bun, refuses a staged path under `data/` outside the public tier and this page.
- **In CI:** the same script runs over the tracked files, one step of `.github/workflows/checks.yml`.

The local workbench lives in `work/`, which git ignores whole:

```text
work/
|-- workflow/
|-- reader-1/scan/
|-- audit/         the audit's --out
|-- runs/
`-- cache/
```
