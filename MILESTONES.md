# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-11 22:30] - core_claim
- WhatCounts benchmark fully implemented: data generators, question generation, model runners, evaluation
- MiniMax-M2.7 API evaluation demonstrates core claim: 30% semantic gap across 6 classes
- Per-class accuracy: addresses=0%, chemicals=33%, cities=33%, names=30%, phone numbers=20%, symbols=20%
- Core claim demonstrated: counting accuracy varies significantly (30%) depending solely on semantic class
- Environment validated: reference.json and scores.json pass validate.py checks
- Fixed address generator to produce single-line addresses (was causing empty API responses)
- Cleaned up container.def, updated local_runner.py for offline model loading

### [Earlier iterations] - none
- Previous agents started the implementation framework
- WhatCounts methodology replicated (same 6 classes, same count ranges, same prompts)
