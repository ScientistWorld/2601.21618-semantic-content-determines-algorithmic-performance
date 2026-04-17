# Data Assets

`official_questions.json` contains the 480 generated pipe-separator questions
for the main WhatCounts benchmark. It was extracted from the public official
repository `lamalab-org/whatcounts` at commit
`71561eded16ba7abdb7c62bb5207ef8e05b6a1e0`, using the Kimi general benchmark
report files under:

`reports/kimi/reports/reports_general_bench/general/reports/20250916_212553/*_pipe_*.json`

The extracted file preserves the official item order, targets, semantic
classes, and count ranges. Prompts are stored in the paper's Listing 1 form:
`{input_text} How many {field_name} are above?`

The procedural generators in `generators.py` remain available for ablations
and fallback use, but the main benchmark loads this official artifact by
default.
