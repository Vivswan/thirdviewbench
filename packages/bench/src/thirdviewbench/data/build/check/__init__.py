"""The root check: one data tier against the store's layout, every gate over the files the store's reader reads.

The gates: tier.yaml and the four tables under each source, the session rows against their
sources, the trajectory rows' references, the continuation rows against tier.yaml's spec, the
profiles tier against its NOTICES.md, git's ignore rules, the sibling tiers, the embedding
rows, and tier.yaml itself.

A data root R at <X>/store/data/<tier> has its profiles tier at <X>/profiles/<tier>, beside the
store and never inside it: the check walks it once and lists it under profiles/, so a line names a
profile file as profiles/<reader>/<file>.yaml, and a profiles/ folder under the root itself is not
in the layout.

Each gate is read under the phase the root is in, a fact of the root and never a flag: sessions
until a tasks file sits under a source, trajectories from then on. The sessions phase is
the root before any paid draft, so its near-duplicate gate needs a verdict: no embeddings file,
no cosine from --near-duplicate or tier.yaml, or no rows to pair is a problem there, where the
trajectories phase says the standing and lets tier.yaml record the gate that ran. A
root with no source under sources/, the public tier's profiles alone, has nothing to embed, so its
missing embeddings file is the notice in either phase. The pairs found name, through the report,
the sessions the selection drops: within a tier the later of a pair by row order, across tiers the
one outside the public tier; a tier whose source names sit outside the rule, the checked one or one
beside it, is compared with nothing, so no such name reaches a pair line or the report, and the
layout names it. A row is named by its file and its number, a session by its id, a content hash,
and a stored value by its kind alone.

The notices file keeps one convention, which the notices guard reads: one second-level heading per
outside document, under it a `- **Used in:**` bullet naming the citing profile files as
<reader>/<file>.yaml, and the document's URLs anywhere in the section's text, each running to the
next whitespace less a closing `.`, `,`, `;` or `:`. The same guard holds every resolved profile's
reader line and rule to the profile library's attribution table, so no attribution or licence form
reaches a prompt.

One module per gate in the order check() runs them: records, readers and tables under every gate;
layout, with notices' lines among its problems; sessions; trajectories; continuations; ignore;
siblings; embeddings; tier_file; and run, the entry.
"""
