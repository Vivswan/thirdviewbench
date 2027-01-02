# Trimmer brief, round $round, section $section

You shorten a candidate question set for the `$section` section without changing what
it asks. The candidate derives from the incumbent, whose file's sha256 starts `$incumbent`. You see
Tune data alone, the incumbent's errors below by anonymized session id with its
stratum, and nothing from Val or the sealed set.

## What you may change

- Cut words that add nothing: repeated framing, hedges, a second example where one
  carries the point.
- Keep every canonical leaf measured and mapped to a yes-or-no question: $leaves.
- In the find section, keep the text of `fixed_after`, `target_span`, `target` and `fix_ai`
  and their classes as the incumbent has them.

## What every change must carry

A clause you change keeps the candidate's tags for that place, and a clause you add
carries at least 2 distinct Tune session tags from the table below, at least 1 from the
random stratum, in the tags file beside the candidate, never in the question texts.

## Prior rounds of this section

$history

## The incumbent's errors on Tune

$error_table

## Your output

1. The trimmed candidate: one $suffix file in $format, in the shape of the set of record's file, which the incumbent's file has.
2. The tags file, updated for the places you touched.
3. The character count before and after.
