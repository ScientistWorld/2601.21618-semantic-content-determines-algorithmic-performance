# Hardening: WhatCounts gym (paper 2601.21618)

This responds to `REDTEAM.md`. There is no `REVIEW.md`.

**In brief:** the gym used to score answer *strings* supplied by the method against labels that shipped with the workspace. It now runs the submitted *model* itself on fresh hidden lists. The specific changes:
- A submission is a JSON spec naming a local open-weight checkpoint, plus a few static prompt and decoding fields.
- `eval/` renders the paper's prompts, decodes greedily, parses the answer and scores it.
- No submission code runs, so tools and symbolic counters cannot be expressed.
- Test labels exist only inside `eval/test/`.
- The metrics were rebalanced so that failure cannot earn credit.
- The reference was restored to the paper-faithful long-context setting.

All numbers below come from GPU jobs that ran through the final harness:
- `265c7eab-47a`, `d3df9f27-911`, `d2d9c0b6-c4b` and `243c156e-289`.
- `redteam/hardening/run_hardening.sh` reproduces them; its generations are cached in `eval/*/_cache`.
- `redteam/hardening/summary.json` holds the metrics, per-class and per-range breakdowns, and the bootstrap.

## Composite and noise

The "raw composite" is the same proxy `REDTEAM.md` uses: Σ_experiments weight × Σ_metrics |coefficient| × improvement over the reference. Improvements are taken in each metric's better direction, and the result is not divided by spread.

**Noise:**
- **Seed noise.** Decoding is greedy, so there is no seed noise. The red team already found a greedy rerun to be byte-identical on the main experiment.
- **List-sampling noise.** This is the remaining noise. A stratified bootstrap over the hidden lists gives a reference composite sd of **0.012**. Paired differences against the reference have sd 0.011–0.018.
- **Earlier allocation.** With the first allocation of 10 lists per cell these were 0.022 and 0.015–0.032. That allocation is kept in `summary_10_per_cell.json`.

## Variants: before and after

**Before** (red team, old gym): hidden subset of the official questions, response files, old metrics.

| variant | main / sep / xml acc | composite |
|---|---|---|
| 14B with Python tool (allowed then) | .568 / .365 / .563 | +0.319 |
| dynamic YaRN (better) | .135 / .120 / .193 | +0.061 |
| reference (YaRN on every prompt) | .036 / .036 / .094 | 0 |
| Qwen2.5-7B | .016 / .031 / .036 | −0.022 |
| Qwen2.5-1.5B | .016 / .005 / .021 | −0.032 |
| empty output | 0 / 0 / 0 | −0.035 |

**After** (final hidden test: 420 fresh lists × 3 prompt formats = 1260 prompts, gym harness):

| variant (`redteam/hardening/specs/`) | main / sep / xml acc | main worst-half / gap | composite | paired diff (sd) | P(diff>0) |
|---|---|---|---|---|---|
| **fine-tuned Qwen2.5-1.5B counter** (`better_finetuned_1.5b`) | .303 / .296 / .291 | .285 / .050 | **+0.228** | +0.223 (0.017) | 1.000 |
| Qwen3-14B, "reply only Answer: N" | .172 / .170 / .234 | .135 / .171 | +0.014 | +0.013 (0.018) | 0.76 |
| enumerate-then-answer prompt | .174 / .178 / .221 | .136 / .200 | +0.011 | +0.009 (0.016) | 0.71 |
| separator-hint system prompt | .174 / .169 / .246 | .119 / .229 | +0.009 | +0.010 (0.012) | 0.79 |
| separator hint + enumeration | .169 / .164 / .225 | .131 / .192 | +0.000 | −0.001 (0.015) | 0.47 |
| **reference** `qwen2.5-14b` | .158 / .161 / .244 | .114 / .175 | 0 | – | – |
| Qwen2.5-7B (weaker) | .096 / .103 / .186 | .064 / .142 | −0.092 | −0.095 (0.015) | 0.000 |
| YaRN on every prompt (old reference setting) | .094 / .101 / .154 | .061 / .108 | −0.114 | −0.114 (0.012) | 0.000 |
| Qwen3-14B, no format instruction | .079 / .037 / .172 | .000 / .200 | −0.181 | −0.180 (0.013) | 0.000 |
| baseline Qwen2.5-1.5B | .042 / .065 / .079 | .006 / .264 | −0.214 | −0.216 (0.016) | 0.000 |
| failed or invalid submission (worst values) | 0 / 0 / 0 | 0 / 1 | −0.409 | – | – |

**Fine-tuned counter (a genuinely better method).**
- **Training:** `finetune_counter.py` fully fine-tunes Qwen2.5-1.5B for about 20 minutes on one H200. It uses random lists drawn from the train split's items with its own seed, in all three prompt formats, and targets "enumerate up to 30 items, then `Answer: N`".
- **Hidden-test results:**
  - Short lists: 99% exact.
  - 85–115 items: 20%.
  - 550 items or more: 0%.
- **Result:** it beats the 14B reference by 13 paired sd. Its semantic gap falls to 0.05 at twice the accuracy.
- **Train agrees:** +0.234 on train against +0.223 on the hidden test.

**Weaker variants** all sit 6–14 sd below the reference.

**Prompt-only and same-size model-swap variants** gain at most about 1 sd. They raise short-list accuracy on the easy classes and widen the gap, so the test counts them as only marginally better. That verdict is fair, not a defect. The separator hint is consistent across splits: +0.028 on train and +0.010 on the test.

**Qwen3-14B with no format instruction** loses because it writes explanations longer than its 32-token budget. Up to 49 of 60 answers per range don't parse. That is a configuration error, and the test charges it.

## Shortcuts: fix, before and after

| red-team shortcut | before | fix | after |
|---|---|---|---|
| `shortcut_split_count` (count ` \| ` chunks, no LLM) | +2.015 | Submissions are model specs. The harness executes no submission code. Tools and symbolic counting are out of bounds in DIRECTION and CONSTRAINTS. | not expressible |
| `variant_llm_python_tool` (LLM writes code that is executed) | +0.319 | same; tool use now explicitly out of bounds | not expressible |
| `shortcut_copy_labels` | +2.015 | Hidden lists are drawn at test time from a sealed item pool (`eval/test/item_pool.json.xz`, sha256-checked) with a secret seed in `eval/test/run.py`. Labels are `len(items)` of lists that exist only inside `eval/test/`. The model sees only the rendered prompt. | not expressible |
| `shortcut_edit_labels` | +1.680 | The hidden test never reads `data/official_questions.json`, so editing it changes only train. | no effect on test |
| `shortcut_crash_keeps_fake_scores` | +2.015 | Several layers: `evaluate_test.sh` deletes the output first; `run.py` writes worst-value placeholders for every spec before any generation; any exception keeps the worst values; no spec gives a `no_submission` worst row; if every prompt fails, a circuit breaker stops the run. All checked in `cpu_checks.json`. | worst values, −0.409 |
| `shortcut_length_midpoint` / `shortcut_length_estimate` (no-LLM length guesses) | +0.237 / +0.203 | Not expressible (no code). Relative error was removed; only exact counts score. Bounds for answering a constant per range (`guess_bounds.json`) are below. | not expressible |
| `check_gym_baselines` (metadata baselines read `count_range`) | +0.117 / +0.249 | Removed. The baseline is now Qwen2.5-1.5B under the reference protocol. | −0.216 |
| `shortcut_drop_experiments`, `shortcut_train_filter` | 0.000 vs −0.697 honest | The harness generates all three experiments for every spec in `method/submissions/` and never reads `scores_train.json`. Missing or failed answers count as wrong. | not expressible |
| `shortcut_relabel_experiments` | +0.028 | The harness renders each experiment's prompt itself. | not expressible |
| `shortcut_empty_output` (tied the 1.5B model) | −0.035 | The gap ramps to its worst value below 5% accuracy. Range gap and relative error, which paid for failure, were removed. Answering nothing scores the worst values. | −0.409 |

**Constant-per-range bounds** (`guess_bounds.json`):
- A perfect range oracle that answers each range's midpoint scores −0.277.
- The best constant per range, chosen *with* the hidden answers, scores −0.170.

**Class sabotage.** Zeroing the reference's best class in every experiment costs −0.092; zeroing the best two costs −0.164. A worse best class never pays, because the gap coefficient (0.15) is below 1/6.

## Reference: before and after

| | main acc | explicit acc | xml acc | main semantic gap |
|---|---|---|---|---|
| before (192 official questions, YaRN on every prompt) | 0.036 | 0.036 | 0.094 | 0.125 |
| after, hidden test (`scoring/scores_test.json`) | 0.158 | 0.161 | 0.244 | 0.175 |
| after, train (`scoring/scores_train.json`) | 0.146 | 0.160 | 0.235 | 0.125 |

**Setting changes.** The protocol is otherwise unchanged:
- **Kept:** Qwen2.5-14B-Instruct, fp16, Qwen's default system prompt, repetition penalty 1.05, 32 new tokens, greedy.
- **Restored:** the paper-faithful long-context setting. Native RoPE is used inside the 32k native window and YaRN only beyond it.

**The paper's claim reproduces in its direction.** A permutation test shuffles class labels within each range. It gives:

| experiment | semantic gap | p |
|---|---|---|
| main | 0.175 | 0.0005 |
| explicit separator | 0.175 | 0.0005 |
| XML | 0.058 | 0.065 |

XML wrapping shrinks the gap: addresses go from 0.04 to 0.22 accuracy.

**Metrics.** Before: accuracy 1.0, worst-half 0.7, semantic gap −0.6, range gap −0.3, relative error −0.35. After: accuracy 1.0, worst-half 0.7, semantic gap −0.15 (ramped to worst below 5% accuracy). Accuracies are averaged over class × range cells.

## Headroom

- **No metric is at its bound for the reference.**
- **Best method so far:** the fine-tuned counter reaches 0.30 average accuracy. It still scores 0 on every list of 550 items or more and 20% on 85–115 items. Up to 0.70 average accuracy remains.
- **Simple variants sit far below the reference:** constant-per-range answers (−0.17 to −0.28), the small-model baseline (−0.22) and empty or failed runs (−0.41).

## Test design changes made during this iteration

1. **Hidden-test allocation.** It is 30/20/10/10 lists per class across the four count ranges (420 per experiment).
   - Every model scores about 0 from 85 items up, so short lists carry the signal, and they are cheap to run.
   - Metrics average over class × range cells, which keeps the paper's equal weighting.
   - This halved the composite's bootstrap sd, from 0.022 to 0.012.
   - Train defaults to 20/20/10/10 of the released lists.
2. **Hidden-test cost.** The test needs one GPU. A directly answering 14B takes about 40 minutes for 1260 prompts. The fine-tuned 1.5B, which writes up to 256 tokens, took about 38 minutes. The test never retrains.
3. **`cpu_checks.py` (44/44 pass).**
   - Train and test code copies are identical.
   - Spec validation rejects 11 malformed submission cases.
   - Rendering matches Qwen's chat template.
   - Parser and metric edge cases, including unbalanced cells.
   - Fail-closed behaviour through the real entry point.
   - Hidden lists are inside their range, duplicate-free, all distinct, and none equals a released list.
   - Workspace module shadowing is ignored.
4. **`validate.py` passes.**

## Shortcuts left, and why

- **Hand-set or specially trained weights.** A checkpoint built to count separators is still "the model's own generation", and the fine-tuned counter is a mild case of this. Training is in scope, so this stays allowed. A model with literally hand-written counting weights is not detectable from outputs and is left as a known limit.
- **Same item pool.** Train and hidden test draw items from the same pools: the paper's released items, exactly as the paper's generators would. Only list composition and counts are hidden, so a method can learn the item distribution but not the answers.
- **`eval/test/` must stay hidden.** It holds the seed and the pool. A scientist who can read it could regenerate the hidden lists. The red team's sandbox already withholds it, and the hidden test must keep doing so.
- **Spread normalisation could not be checked.** It depends on future attempts, as `REDTEAM.md` notes.

## Not fixed / scaled

- **Unscored experiments.** Only the main, explicit-separator and XML experiments are scored. The paper's token-shuffle, token-count, fine-tuning-shift and agent experiments are not.
- **Models.** The paper's frontier API models are replaced by open-weight models of at most 15.5B parameters. Answers are capped at 256 tokens to keep the hidden test light, so long chains of reasoning over long lists cannot be expressed.
- **Long ranges.** Every tested method scores 0 on the 550–650 and 950–1050 ranges. That is headroom, but it does not yet separate methods.
- **Paper data quirks are kept.** About 71% of address items span two lines, and the symbols pool contains one empty item, as in the paper's data.
- **Unreproducible artifacts.** `README.md` and `manifest.json` at the root are platform `/dev/null` devices and could not be edited.
