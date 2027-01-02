# Proposer brief, round $round, section $section

You propose one candidate question set for the `$section` section, derived from the
incumbent, whose file's sha256 starts `$incumbent`. You see Tune data alone: the incumbent's
errors below, by anonymized session id with its stratum. You never see Val or the
sealed set, and nothing here comes from them.

## What you may change

- Reword, split, add or drop questions and class descriptions of the `$section` section.
- Keep every canonical leaf measured and mapped to a yes-or-no question of the section: $leaves.
- In the find section, keep the text of `fixed_after`, `target_span`, `target` and `fix_ai`
  and their classes as the incumbent has them.

## What every change must carry

The support rule: every place you add, change or delete carries 2 or more distinct
Tune session tags, at least 1 of them from the random stratum, each a session the table
below lists in error on this section's rows. The tags go in a tags file beside the
candidate, never in the question texts:

    {"clauses": {"$section.questions.<name>": [{"session": "<id>", "stratum": "random"}, ...]}}

A place is `<section>.questions.<name>` for a question's text,
`<section>.choices.<name>.<class>` for a class description, and `<section>.overall`
for the section's overall declaration, its question and class. A deleted question or
class is a changed place too. A tag on a place you did not change is refused.

## Prior rounds of this section

$history

## The incumbent's errors on Tune

$error_table

## Your output

1. The candidate question set: one $suffix file in $format, in the shape of the set of record's file, which the incumbent's file has.
2. The tags file.
3. Three lines on what you changed and why, by the places changed.
