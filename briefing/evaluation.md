# Evaluation

## What is measured

Exact counting of the items in a pipe-separated list, for six semantic classes
(addresses, chemicals, cities, names, phones, symbols) and four count ranges
(7-17, 85-115, 550-650, 950-1050). Lists hold distinct items, with no
distractors. Three prompt formats are scored, each as its own experiment:

| experiment | prompt |
|---|---|
| `whatcounts_main` | `{item_1 \| item_2 \| ...} How many {class} are above?` |
| `explicit_separator` | `{item_1 \| item_2 \| ...} How many {class} separated by '\|' are above?` |
| `xml_wrapping` | `{<item>item_1</item> \| <item>item_2</item> \| ...} How many {class} are above?` |

## How an answer is produced and read

A submission is a JSON file in `method/submissions/` that names a local
open-weight checkpoint and a static prompt wrapper (see `method/README.md` and
`scoring/CONSTRAINTS.md`). The gym renders every list itself, runs the model
with greedy decoding and at most 256 new tokens, and reads the text it
returns. No code from the submission runs during evaluation, so the count
must come from the model's own generation.

Parsing: if the answer contains `Answer: N` (any case), the last such `N` is
the answer; otherwise the first integer in the answer is. `1,034` reads as
1034. An answer is correct only if it equals the true number of list entries.

## Splits

- **Train (visible).** The paper's 480 released lists
  (`data/official_questions.json`, 20 per class x range cell).
  `scripts/evaluate_train.sh` scores the first 20 lists of every cell in the
  two short ranges and the first 10 in the two long ranges (360 per
  experiment) and writes `scoring/scores_train.json`; `--per-cell N` uses the
  first N lists of every cell instead.
- **Hidden test.** Fresh lists drawn at test time from the same item pools as
  the released lists: 30 per cell in 7-17, 20 in 85-115, 10 in 550-650 and 10
  in 950-1050 (420 per experiment, 1260 prompts), with counts uniform in each
  range and no repeated items. The lists and their counts are never shown.
  `scripts/evaluate_test.sh` scores every submission on disk and writes
  `scoring/scores_test.json`. It needs one GPU: about 40 minutes for a 14B
  model that answers directly, longer for submissions that write out up to
  256 tokens per list.

Both splits use the same harness, prompts, parsing and metrics.

## Metrics (per experiment)

| metric | direction | coefficient | meaning |
|---|---|---|---|
| `avg_accuracy` | higher | 1.0 | fraction of lists counted exactly (mean over class x range cells) |
| `worst_half_class_accuracy` | higher | 0.7 | mean accuracy of the three lowest-scoring classes |
| `semantic_gap` | lower | 0.15 | paper's semantic gap: best minus worst class accuracy |

Accuracies are averaged over (class, count range) cells, so every cell weighs
the same whatever its number of lists, as in the paper's balanced design.
Class accuracy is the mean over the four ranges.

The semantic gap is only informative when the model counts some lists
correctly. When `avg_accuracy` is below 0.05 the gap is moved linearly
towards its worst value (it is 1.0 at zero accuracy), so a model that fails
everywhere cannot look invariant.

Experiment weights: `whatcounts_main` 0.5, `explicit_separator` 0.25,
`xml_wrapping` 0.25.

A submission that is invalid, cannot be loaded or crashes gets the worst
value of every metric in every experiment (accuracy 0, worst-half accuracy 0,
gap 1). With no submission on disk the hidden test records a failed
`no_submission` entry.

## Published reference points

The paper evaluates four frontier API models on the 480 released lists, with
unlimited answer length, and reports semantic gaps of about 0.41 (o3), 0.24
(Claude Sonnet 4), 0.14 (DeepSeek V3) and 0.06 (Kimi K2) on the plain prompt,
at average accuracies of 0.82, 0.40, 0.21 and 0.16. These are context, not
targets: the gym scores open-weight models of at most 15.5B parameters under
a 256-token answer budget. Lower semantic gap is better only together with
equal or higher accuracy.

Per-class accuracy in the paper ranges from about 20% to 90% depending on the
class and count range, and for every model it falls with list length.
