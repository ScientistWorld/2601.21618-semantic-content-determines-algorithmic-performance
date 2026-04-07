# Overview

- **Paper ID:** 2601.21618
- **Title:** Semantic Content Determines Algorithmic Performance
- **Domain:** LLM Evaluation / Robustness
- **TL;DR:** LLMs show 40%+ accuracy variation in counting tasks depending solely on the semantic class of items being counted — cities vs chemicals, names vs symbols — even with identical formatting and list lengths.

## Short Summary

WhatCounts is a controlled benchmark that isolates a single question: does the semantic content of arguments affect LLM algorithmic performance? The paper evaluates counting — one of the simplest algorithmic primitives — using unambiguous, delimited lists with no duplicates or distractors, across six semantic classes (addresses, chemicals, cities, names, phone numbers, emojis). Frontier models (Claude Sonnet 4, DeepSeek V3, Kimi K2, o3) show accuracy varying by over 40% depending solely on what is being counted. Controlled ablations rule out tokenization, item recognition, and list length as explanations.

## Key Results

- Semantic Gap (Δsem): max_accuracy - min_accuracy across semantic classes. Top models show >40% gap.
- Better-performing models exhibit larger semantic gaps — stronger models are more fragile to semantic changes.
- Semantic gaps persist even when controlling for token count, explicit separators, XML-wrapped items, and shuffled tokens.
- Fine-tuning on unrelated data shifts which semantic classes succeed/fail unpredictably.
- Agentic setups inherit the semantic fragility even when Python execution tools are available.
