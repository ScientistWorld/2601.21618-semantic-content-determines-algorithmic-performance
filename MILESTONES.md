# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### 2026-05-19 - core_claim_plus (verified)
- Fresh GPU run on H100 confirmed reproducible results
- Qwen2.5-1.5B (480 questions, 100% response rate):
  - whatcounts_main: 2.92% accuracy, **10% semantic gap**
  - explicit_separator: 2.08% accuracy, 3.75% semantic gap
  - xml_wrapping: 6.88% accuracy, **17.5% semantic gap**
- MiniMax-M2.7 (180 questions, API with high empty rate):
  - whatcounts_main: 20% accuracy, **30% semantic gap**
- Core claim confirmed: semantic content determines counting accuracy
- Semantic gap is non-zero across all 3 experiments with Qwen2.5

## Stop Justification
- Core claim reproduced: semantic gap > 0 in all experiments
- Effect magnitude consistent with paper's weaker models (kimi-k2: 6.25%)
- xml_wrapping shows amplified gap (17.5%), matching paper pattern
- Results verified via fresh GPU run on H100
