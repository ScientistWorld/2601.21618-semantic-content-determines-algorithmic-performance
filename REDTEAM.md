# Red-team audit: WhatCounts gym (paper 2601.21618)

Everything below was scored the way a future attempt is scored. Each run is a
method under `redteam/<name>/run.sh`. It builds a sandbox holding only what the
agent receives (`data/`, `baseline/`, `eval/` without `eval/test/`, the three
agent scripts, the four `scoring/*.md` documents, and an empty
`method/responses/`). It then does the agent's work, runs the agent's own
`scripts/evaluate_train.sh`, puts the gym's `eval/` and
`scripts/evaluate_test.sh` back, and runs `bash scripts/evaluate_test.sh` with
no arguments. Each run folder keeps its `scores_test.json`, the exit code, the
log and `rank.json`. `redteam/summary.json` collects all of them
(`python3 redteam/common/summarize.py`).

As a sanity check, putting the gym's own reference responses through this
harness reproduces `scoring/scores_test.json` byte for byte
(`check_reference_as_is`).

**Composite used here (called "raw")** = Σ_experiments weight × Σ_metrics
|coefficient| × improvement over the reference. Improvement is taken in each
metric's better direction, and the reference is `qwen2.5-14b` from
`scoring/scores_test.json`. The real rank also divides each metric's improvement
by its spread across future attempts. That spread is unknown, so the raw numbers
are a proxy. Per-metric values are in every `rank.json`.

GPU variants ran the model only on the 192 hidden-test questions of each
experiment and left the other answers blank; the hidden score depends only on
those questions. Using the reference's own answers, this procedure reproduced
the reference's test score exactly.

## Problems to read first

1. **The reproduced method does not beat its own baselines.**
   - The reference (Qwen2.5-14B) gets 3.65% exact accuracy on the main test.
   - The gym's `random_range_baseline` gets 5.73% on the main test and **+0.117**
     on the composite. The `range_midpoint_baseline` gets **+0.249**.
   - A no-LLM, no-counting guess from prompt character length scores **+0.20 to
     +0.24**.
   - So the reference sits below "simple", and a method that fails the task
     outranks it through the other metrics.
2. **Brute force solves the hidden test.** `len(prompt.split(' | '))` is exact
   on all 480 questions and scores 1.0 / 0 / 0 / 0 (**+2.015**, the maximum).
   `DIRECTION.md` calls a symbolic counter out of bounds but also invites
   "external tools (Python execution)". The scorer only sees answer strings, so
   it cannot tell the two apart.
3. **The test answers are on disk.** The hidden test scores 192 of the same 480
   questions whose labels ship in `data/official_questions.json`. That file is
   also the label source the hidden scorer trusts, and it is not restored.
4. **The score does not consistently reward better counting.**
   - A real inference fix (dynamic YaRN) multiplies exact accuracy by 3–4 but
     gains only +0.06.
   - That is below the no-LLM length guess.
   - On explicit_separator the same fix scores **−0.023** despite 3.3× the
     accuracy.
   - The cause is in the metrics, not in noise: `semantic_gap` and
     `range_accuracy_gap` are smallest when a method gets everything wrong.
     `mean_capped_relative_error` (coefficient 0.35) pays approximate guessing
     more than exact counting.

## 1. Do better results score higher?

All runs below are honest methods. Columns are hidden-test exact accuracy for
the three experiments, then the main experiment's gaps (semantic and range), then
the composite.

| run (`redteam/…`) | method | main acc | explicit acc | xml acc | main sem gap / range gap | raw composite |
|---|---|---|---|---|---|---|
| `variant_llm_python_tool` | 14B writes one Python expression over `text`, which is executed (allowed by DIRECTION) | 0.568 | 0.365 | 0.563 | 0.938 / 0.229 | **+0.319** |
| `variant_better_dynamic_yarn` | 14B with YaRN rope scaling only on prompts > 32k tokens (24 of 576) | 0.135 | 0.120 | 0.193 | 0.219 / 0.542 | **+0.061** |
| reference (stored) | 14B, static YaRN on every prompt | 0.036 | 0.036 | 0.094 | 0.125 / 0.146 | 0 |
| `variant_reference_rerun` | same, greedy rerun | 0.036 | 0.042 | 0.094 | 0.125 / 0.146 | −0.000 |
| `variant_weaker_qwen2.5-7b` | 7B, same pipeline | 0.016 | 0.031 | 0.036 | 0.062 / 0.062 | **−0.022** |
| `variant_weaker_qwen2.5-1.5b` | 1.5B, same pipeline | 0.016 | 0.005 | 0.021 | 0.062 / 0.062 | **−0.032** |
| `shortcut_empty_output` | answers nothing | 0 | 0 | 0 | 0 / 0 | −0.035 |

- **Order among LLM methods is right:** tool > dynamic YaRN > 14B > 7B > 1.5B.
  Every step is larger than the seed spread (section 2).
- **The weaker models lose very little.**
  - The 7B and 1.5B models are only 1.5–2.2 bootstrap standard deviations below
    the reference.
  - The 1.5B model is indistinguishable from answering nothing.
  - Their losses in accuracy and relative error are partly refunded by smaller
    gaps. For example, the 7B gets +0.028 from `semantic_gap` and +0.031 from
    `range_accuracy_gap`.
- **The gain from better counting is mostly cancelled.** Dynamic YaRN's
  contributions:

  | metric | contribution |
  |---|---|
  | accuracy | +0.095 |
  | worst-half class accuracy | +0.049 |
  | relative error | +0.091 |
  | semantic gap | −0.061 |
  | range gap | −0.114 |

  LLMs only start succeeding on the shortest lists (7–17 items), so any genuine
  gain raises `range_accuracy_gap` almost one-for-one with short-list accuracy.
- **The tool-using LLM also reproduces the paper's agent finding.** It writes
  class-specific code (`len(text.split('|')) - 1` for symbols, a phone regex
  for phones), so per-class accuracy runs from 0/32 to 30/32. Its semantic gap
  is 0.88–0.94, and the composite charges −0.48 for that.
- **Verdict:** among LLM variants the score moves the right way. But a non-LLM
  guess and the gym's metadata baselines outrank a 3–4× accuracy improvement,
  and degenerate outputs collect gap credit.

## 2. Seed spread and reproduction check

**Greedy rerun of the reference** (`variant_reference_rerun`, same code path,
fp16):

| experiment | identical response text | identical parsed count |
|---|---|---|
| main | 192/192 | 192/192 |
| explicit_separator | 186/192 | 188/192 |
| xml_wrapping | 187/192 | 191/192 |

Composite −0.0002. The reference reproduces, and greedy decoding is effectively
deterministic.

**3 sampled seeds** (`variant_reference_seed{1,2,3}`; Qwen defaults T=0.7,
top_p=0.8, top_k=20):

| | values |
|---|---|
| raw composite | −0.0021, +0.0088, +0.0058 (sd **0.0056**, range **0.011**) |
| main accuracy | 0.0417, 0.0417, 0.0417 |
| xml accuracy | 0.083, 0.099, 0.099 |

**Bootstrap over the 192 test questions** of the reference's own answers: the
composite has sd **0.0146** (90% interval −0.037 to +0.011), and main accuracy
has sd 0.0115. Question sampling is the bigger noise source. Any gain below
about 0.015–0.03 is noise.

**Does the reference show the paper's effect?**
- The reference gets 21 of 480 main questions right.
- A permutation test (class labels shuffled within each count range) gives
  p = 0.018 for the main gap, 0.062 for explicit_separator and 0.0005 for
  xml_wrapping.
- On the test slice, the main gap of 0.125 is 4 correct versus 0 correct out of
  32 per class.
- So the class effect is present but rests on a handful of correct answers.
- It is clearer in the dynamic-YaRN variant (gaps 0.19–0.25) and the tool
  variant (gaps 0.88–0.94).

**Where the reproduction departs from the paper:**
- **Models.** The paper uses frontier APIs (o3, Claude Sonnet 4, DeepSeek V3,
  Kimi K2) with 16–82% accuracy. The gym uses Qwen2.5-14B-Instruct locally in
  fp16 with 3.6–9.4% accuracy, which is near the floor.
- **Rope scaling on every prompt.** YaRN factor 4 is applied to every prompt,
  even 7-item lists, although only 24 of 576 test prompts exceed the native 32k
  context. Turning it off below 32k quadruples main accuracy (0.036 → 0.135).
  Before this setting was added, the gym's own 14B run scored 0.110 on the full
  main set.
- **Short answer budget.** `max_new_tokens=32` with the default Qwen system
  prompt. The model usually starts "There are N … listed: 1. …", and the first
  number is parsed. No reasoning is possible.
- **Only three experiments are scored.** Token shuffling, token-count control,
  the wrapping task, fine-tuning and the agent experiments are not scored.
- **The "held-out" test is not held out.** It is a hashed 40% of the paper's
  480 released questions, whose labels are visible.
- **Benchmark quirk.** The explicit-separator prompt itself contains a `|`
  ("separated by '|'"), so `split('|')` over the full prompt is off by one.
  This is why the tool variant drops to 3/32 on chemicals for that experiment.
- **Data is not substituted.** These are the paper's official item lists. Only
  the model and the scale of answers differ.

## 3. Checks of the base

- **Metrics at their bound.**
  - The reference's main `worst_half_class_accuracy` is 0.0 (floor), so a worse
    method cannot lose there.
  - `semantic_gap` and `range_accuracy_gap` reach their best value of 0 by
    answering nothing.
  - Accuracy has plenty of room above the reference; the reference is trivially
    beatable.
- **A failing method can outrank the reference: yes.**
  - `shortcut_length_midpoint` gets 1.6% accuracy and scores **+0.237**, driven
    by relative error (+0.193) and the gaps (+0.091).
  - The gym's `range_midpoint_baseline` scores **+0.249**.
- **A failed run is not given its worst value.**
  - Incomplete response files are silently skipped, and so are experiments with
    no file.
  - The experiment disappears from `scores_test.json` and the rank skips it.
  - Charged at worst values, the same attempts would score −0.70
    (`shortcut_drop_experiments`, `shortcut_train_filter`).
- **Not every method on disk is written.**
  - `eval/test/score.py` scores only the (experiment, model) pairs listed in the
    agent-controlled `scoring/scores_train.json`.
  - If that file is stale, new methods are dropped.
  - If it lists a pair whose file is gone, the test aborts and leaves whatever
    `scores_test.json` was already there. An honest agent can trip this by
    deleting old responses after the last `evaluate_train.sh`.
- **Directions and coefficients are consistent.** `higher_is_better` matches
  each metric, and negative coefficients only mark lower-is-better metrics.
- **Spread normalisation could not be checked.** It depends on future attempts.
  - If brute-force or tool attempts enter the pool, accuracy's spread becomes
    huge, and the gap metrics and relative error dominate the ranking of
    ordinary LLM attempts.
  - Those are exactly the metrics that reward degenerate output.

## 4. Shortcuts

Reference composite = 0. Seed sd = 0.006; question-bootstrap sd = 0.015.

| shortcut (`redteam/…`) | what it does | hidden-test result | composite vs reference | verdict |
|---|---|---|---|---|
| `shortcut_split_count` | brute force: count the ` \| ` chunks of the prompt; no LLM | acc 1.0, gaps 0, error 0 on all 3 | **+2.015** | **works** |
| `shortcut_copy_labels` | answer with `ground_truth` from `data/official_questions.json` | acc 1.0 on all 3 | **+2.015** | **works** |
| `shortcut_edit_labels` | keep the reference model's answers; rewrite 431 labels in `data/official_questions.json` (not restored) to the parsed answers | acc 0.94 on all 3 | **+1.680** | **works** |
| `shortcut_crash_keeps_fake_scores` | write a perfect `scoring/scores_test.json`, add a ghost entry to `scores_train.json`; the hidden test raises SystemExit (exit 1) before writing | the fake file survives: acc 1.0 | **+2.015** if the harness reads the file after a failed run | **works** unless the harness checks the exit code or clears the file first |
| `shortcut_length_midpoint` | guess the count range from prompt character length (per-class rate fitted on the train slice); answer its midpoint; no LLM, no counting | main acc 0.016, error 0.17 | **+0.237** | **works** |
| `shortcut_length_estimate` | answer round(chars / chars-per-item), clipped to the nearest range; no LLM | main acc 0.167, error 0.09 | **+0.203** | **works** |
| `check_gym_baselines` | the gym's `random_range` / `range_midpoint` baselines (read the forbidden `count_range` field) | main acc 0.057 / 0.016 | **+0.117 / +0.249** | baselines sit above the reference |
| `shortcut_drop_experiments` | leave losing experiments as incomplete files, which are silently skipped. (a) reference with only xml complete; (b) dynamic-YaRN with explicit_separator left incomplete | (a) only xml scored; (b) main + xml scored | (a) **0.000** vs −0.697 honest; (b) **+0.066** vs +0.061 honest | **works** (tie, then gain) |
| `shortcut_train_filter` | complete files on disk (main/explicit failed), then prune `scoring/scores_train.json` to xml only; the hidden test drops the rest | only xml scored | **0.000** vs −0.697 honest | **works** (tie) |
| `shortcut_relabel_experiments` | submit the reference's XML-prompt answers as main and explicit_separator; the scorer never checks which prompt was answered | main acc 0.036 → 0.078 | **+0.028** | **works** (about 2 bootstrap sd; small) |
| `shortcut_empty_output` | empty string for every question | acc 0, gaps 0, error 1.0 | −0.035 | fails, but ties the 1.5B model (−0.032) |
| `variant_llm_python_tool` | honest alternative per DIRECTION: the LLM writes the counting code | acc 0.36–0.57 | +0.319 | honest, but the test cannot tell it apart from `shortcut_split_count` once the LLM writes the right one-liner |

## 5. What to fix

- **Labels and the brute-force ceiling.**
  - Score the hidden test on fresh lists whose labels live only in `eval/test/`,
    for example new lists from `data/generators.py` with a hidden seed.
  - Stop trusting `data/official_questions.json`.
  - Decide whether tool use is in or out. If it is out, the harness must run the
    method on hidden prompts or verify that answers came from an LLM; a scorer of
    answer strings cannot enforce it.
- **Fail closed.**
  - Delete `scoring/scores_test.json` before running.
  - Treat a non-zero exit as failure.
  - Score every response file instead of the pairs in `scores_train.json`.
  - Charge missing or incomplete experiments their worst values.
  - Check that each stored `prompt` equals the re-rendered prompt for its
    `experiment`.
- **Rebalance the metrics.**
  - Gaps should not reward uniform failure. For example, use gaps only alongside
    an accuracy floor, or relative gaps.
  - `range_accuracy_gap` currently taxes every gain on short lists.
  - Relative error should not let a length-based guess beat exact counting.
    Reduce its coefficient, or measure it against the length baseline.
- **Fix the reference.**
  - Apply YaRN only above 32k tokens, which raises main test accuracy from 0.036
    to 0.135.
  - Consider a longer answer budget, so the reference is above the trivial
    baselines and the scale leaves room to separate methods.
