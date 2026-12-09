# Research Direction

## Research Problem
LLMs show a "semantic gap": their accuracy at counting the items of a list
changes with what the items are (cities versus chemicals, names versus
symbols), although counting should not depend on meaning. The question is how
to make an LLM count exactly and invariantly across semantic classes.

## Core Contribution
The paper's contribution is the WhatCounts benchmark, which isolates semantic
invariance as a measurable property of LLMs. The scientist works on
**improving LLM counting accuracy without increasing semantic dependence**:
higher exact accuracy, especially on the classes the model handles worst,
with a gap that does not grow.

## Approach Scope
Anything that changes what the model itself generates is in scope, for example:
- Prompting strategies (system prompts, instructions, answer formats,
  in-context examples) within the static-text and 256-token budgets
- Fine-tuning or other training of an open-weight model (merged into the
  submitted weights), including training on synthetic lists
- Training objectives that encourage class-invariant item counting
- Choice of base model within the architecture and 15.5B-parameter limits
- Long-context handling through the allowed RoPE policies or the checkpoint
  configuration

## Out of Bounds
- Tool use, code execution or any non-LLM component that computes the count
  (the paper's question is whether the LLM counts; a symbolic counter answers
  a different one). The harness runs no submission code.
- Models above 15.5B parameters, closed models, or custom model code.
- Any access to the hidden test lists.
- Improving average accuracy by trading it for a much larger semantic gap,
  or lowering the gap by making the best classes worse.
- Reporting scores without running the evaluation.
