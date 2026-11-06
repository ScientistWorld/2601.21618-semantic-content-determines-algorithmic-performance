# Semantic Content Determines Algorithmic Performance

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2601.21618"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2601.21618-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2601.21618](https://arxiv.org/abs/2601.21618) |
|:---|:---|
| **Domain** | LLM Evaluation / Robustness |
| **TL;DR** | LLMs show 40%+ accuracy variation in counting tasks depending solely on the semantic class of items being counted — cities vs chemicals, names vs symbols — even with identical formatting and list lengths. |

## Summary

WhatCounts is a controlled benchmark that isolates a single question: does the semantic content of arguments affect LLM algorithmic performance? The paper evaluates counting — one of the simplest algorithmic primitives — using unambiguous, delimited lists with no distractors, across six semantic classes (addresses, chemicals, cities, names, phones, symbols). Frontier models (Claude Sonnet 4, DeepSeek V3, Kimi K2, o3) show accuracy varying by over 40% depending solely on what is being counted. Controlled ablations rule out tokenization, item recognition, and list length as explanations.

## Problem

Do LLM counting abilities depend on the semantic content of what is being counted? Specifically, do models show different accuracy when counting cities vs chemicals, names vs symbols, even when all other factors (formatting, list length, token count, separator) are held constant?

## The paper's method

WhatCounts: an atomic benchmark isolating semantic invariance in LLM counting. Unlike prior work that conflates semantic sensitivity with reasoning complexity or prompt variation, WhatCounts is minimal: count items in an unambiguous, delimited list with no duplicates, distractors, or reasoning steps.

## Key results of the paper

- Semantic Gap (Δsem): max_accuracy - min_accuracy across semantic classes. Top models show >40% gap.
- Better-performing models exhibit larger semantic gaps — stronger models are more fragile to semantic changes.
- Semantic gaps persist even when controlling for token count, explicit separators, XML-wrapped items, and shuffled tokens.
- Fine-tuning on unrelated data shifts which semantic classes succeed/fail unpredictably.
- Agentic setups inherit the semantic fragility even when Python execution tools are available.

## Run it

```bash
pip install sciworld
sw research 2601.21618 --mode innovate --agent claude-code
sw evaluate 2601.21618
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

