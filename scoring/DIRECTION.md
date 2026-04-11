# Research Direction

## Research Problem
This paper demonstrates that LLMs exhibit a "semantic gap" — their counting accuracy varies by over 40% depending solely on what semantic class of items they're counting (cities vs chemicals, names vs symbols). This violates the fundamental algorithmic invariant that operations should be content-agnostic. The question is: how can we build LLMs that are truly invariant to the semantic content of their inputs when performing algorithmic tasks?

## Core Contribution
The paper's novelty is the WhatCounts benchmark that isolates semantic invariance as a measurable property of LLMs. The scientist must work on **improving semantic invariance in LLM algorithmic capabilities** — specifically, reducing the semantic gap while maintaining or improving overall accuracy.

## Approach Scope
The scientist may explore any approach that:
- Reduces the semantic gap (max-min accuracy across semantic classes) in counting or similar algorithmic tasks
- Maintains or improves average accuracy across all semantic classes
- Works at the model level (training, fine-tuning, prompting strategies) or system level (pipelines, tool use)

Specifically, the scientist could:
- Design training objectives that encourage semantic-invariant representations
- Develop prompting strategies that reduce semantic sensitivity
- Use external tools (Python execution, etc.) to achieve semantic invariance
- Fine-tune models on semantic-invariant tasks
- Design ensemble or calibration methods to reduce class-dependent biases

## Out of Bounds
- Switching to a completely different paradigm (e.g., building a symbolic counting engine instead of improving the LLM). The goal is to make LLMs more semantically invariant, not to replace them with non-LLM approaches.
- Improving average accuracy at the cost of dramatically increasing the semantic gap (trading one problem for another).
- Using proprietary models that aren't open-weight (the scientist must work with models they can run).
- Submitting scores without actually running the method — fabricating results.
