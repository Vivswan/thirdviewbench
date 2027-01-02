"""Every record the tune loop reads or writes, as pydantic models, one module per concept.

words holds the fixed words and the reason enumeration; inputs the run lists and candidates the
commands take; score the scores and the Round-0 noise reading; loop the loop's identity; gate the
gate's verdict, the Tune selection and the self-test; rounds the rounds log; locks the lock and the
Tune-only locks; replay the sealed replay; brief the brief's pins and bundle and the candidate
validation. Every model forbids a key it does not declare, and the validators recompute every
derived figure from its parts, so a record that disagrees with itself is refused wherever it is
read.
"""
