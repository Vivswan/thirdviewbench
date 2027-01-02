# The data pipeline

The five steps that make the sessions the benchmark scores, in the order they run. This page is the map; every flag is in the command's `--help`.

Two kinds of data come out of it. A reader's own sessions, where the reader's next turn shows whether a reply kept the rule, calibrate the classifier. Public agent sessions give the trajectories a run replays, each with its queries and facts, and the haystack that fills the context out to the far distances.

```mermaid
flowchart LR
  scan["1 audit scan"] -- "candidate turns, then confirmed pairs" --> tune["2 audit tune"]
  tune -- "one question set version" --> audit["3 audit run"]
  audit -- "selection input: the flagged sessions" --> build["5 root build"]
  survey["4 survey"] -- "selection input: shortlist.json per source" --> build
  build -- "one tier, staged then moved into place" --> tiers[("store/data/public<br/>store/data/private<br/>store/data/personal")]
```

## 1. Scan: `audit scan`

- **In:** a reader's own session logs by root, the three word lists, and the reader's hand labels over an earlier pairs table.
- **Out:** `hits.tsv`, `pairs.tsv` (the hits whose prefix holds a phrase, the relays out and the resends folded) and `report.json`.
- **Why:** the confirmed pairs are the ground truth the classifier is tuned and checked against.

## 2. Tune: `audit tune`

- **In:** the pairs and controls as units files split into Tune, Val and a sealed set, and the question set to improve.
- **Out:** a new question set version with each round's report and one sealed replay that admits it or not.
- **Why:** a wording change is a new version, picked on Tune, admitted by Val and replayed once on data it never saw.

## 3. Audit: `audit run`, then `audit report`

- **In:** session logs through the format adapter named on the command, the question set, and the confirmed pairs for the recall check.
- **Out:** `records.jsonl` and `counts.json`, the flagged logs copied into the store; `audit report` writes `report.json` against the reader's answers.
- **Why:** the find call reads the reader's next turn and says whether it pushed back; its answers are the calibration data.

## 4. Survey: `survey`

- **In:** one public source by its registry name at the pinned hub commit, the model tier table and the reference tokenizer.
- **Out:** `summaries.jsonl`, `funnel.json` and `shortlist.json`, the trajectory and haystack candidates a build drafts from.
- **Why:** one table per source, before anything is kept, decides which sources carry trajectories and the haystack.

## 5. Build: `root build`

- **In:** the session records `root draft` wrote: the chosen trajectories with their queries and facts, the haystack, and the personal tier's scrubbed sessions.
- **Out:** the tier at `store/data/<tier>`: `tier.yaml`, the tier's record, and each source's files; `root check` reads it back.
- **Why:** a tier is one layout whatever its source, so a run reads public, private and personal data the same way.

Runs go in `work/`, which git ignores, or outside the checkout; an output folder git would track is refused.
