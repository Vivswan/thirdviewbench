# Merger brief, round $round, section $section

You merge two or more candidate question sets for the `$section` section into one, each
derived from the incumbent, whose file's sha256 starts `$incumbent`. You see Tune data alone, the
incumbent's errors below by anonymized session id with its stratum, and nothing from
Val or the sealed set.

## How to merge

- Take each change on its own: a change carried by more distinct Tune sessions, or by
  sessions from both strata, goes in first; a change that contradicts one already in
  stays out.
- Keep every canonical leaf measured and mapped to a yes-or-no question: $leaves.
- In the find section, keep the text of `fixed_after`, `target_span`, `target` and `fix_ai`
  and their classes as the incumbent has them.

## What every change must carry

Every clause of the merged set that differs from the incumbent carries the tags of the
candidates it came from: at least 2 distinct Tune session tags, at least 1 from the
random stratum, in the tags file beside the merged set, never in the question texts.

## Prior rounds of this section

$history

## The incumbent's errors on Tune

$error_table

## Your output

1. The merged candidate: one $suffix file in $format, in the shape of the set of record's file, which the incumbent's file has.
2. The tags file, every changed place tagged.
3. One line per change taken or left out, with the reason.
