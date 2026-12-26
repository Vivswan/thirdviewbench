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

The private tier holds the paid test split, the single copy of the calibration data, and the paid and surprise profiles. The personal tier holds reader 1's own scrubbed sessions and personal profile.

The hand-written test data under `tests/data/` is no tier and stays tracked.

Inside a tier, every child is optional, and calibration/ sits in the private tier alone:

```text
data/<tier>/
|-- sources/<source>/
|   |-- source.yaml
|   |-- LICENSE.md
|   `-- trajectories/<id>/
|       |-- session.jsonl
|       |-- task.json
|       `-- linked/               optional
|-- haystack/                     a swappable pool of whole sessions
|-- releases/<name>.yaml
|-- profiles/<kind>/<name>.yaml
`-- calibration/                  data/private/ alone, stored once
```

A whole session stays untouched on disk. The tail slice, the stacking (linked sessions first, then the haystack), the truncation and the rule injection happen at run time.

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
