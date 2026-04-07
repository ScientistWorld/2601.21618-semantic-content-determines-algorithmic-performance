# Problem Definition

## Research Question

Do LLM counting abilities depend on the semantic content of what is being counted? Specifically, do models show different accuracy when counting cities vs chemicals, names vs symbols, even when all other factors (formatting, list length, token count, separator) are held constant?

## Why It Matters

Algorithms should be invariant to the meaning of their inputs — counting ten cities should work the same as counting ten chemicals. If LLMs fail this invariance, they are not implementing true algorithmic operators but rather approximating them in a content-dependent way. This matters for agentic pipelines where primitive algorithmic tasks serve as building blocks: content-conditioned failures propagate into system-level brittleness.

## Success Criteria

A robust counting implementation should:
1. Produce accurate counts regardless of semantic class (addresses, chemicals, cities, names, phone numbers, emojis)
2. Show no significant accuracy variation across semantic classes for the same list length
3. Maintain accuracy across different count ranges
4. Remain invariant to formatting choices (separator, XML tags, explicit structure hints)
5. Remain invariant to superficial transformations (token shuffling within items)
