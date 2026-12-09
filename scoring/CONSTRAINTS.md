# Scientist Constraints

## What you submit

Each method is one JSON file in `method/submissions/<name>.json` (name:
letters, digits, `.`, `_`, `-`). The hidden test scores every file there, so
keep only the submissions you want ranked (each costs about one GPU-hour of
hidden-test time for a 14B model). Fields (`method/README.md` has an example):

| field | required | allowed values |
|---|---|---|
| `model_path` | yes | directory of a Hugging Face causal LM, relative to the workspace root |
| `template` | no (`chatml`) | `chatml` (system/user/assistant turns with `<\|im_start\|>`/`<\|im_end\|>`) or `raw` (plain concatenation) |
| `system_prompt` | no (none) | static text or null |
| `user_template` | no (`{prompt}`) | static text containing `{prompt}` exactly once |
| `assistant_prefix` | no (empty) | static text the answer starts with |
| `max_new_tokens` | no (32) | integer 1-256 |
| `repetition_penalty` | no (1.0) | number in [1.0, 1.5] |
| `rope_policy` | no (`dynamic`) | `dynamic` (native RoPE within the checkpoint's native context, YaRN beyond), `static` (YaRN for every input), `config` (checkpoint config as is) |
| `dtype` | no (`float16`) | `float16` or `bfloat16` |
| `description` | no | free text, ignored |

Static text (system prompt, template text, prefix) is at most 8000 characters
in total. Any other field makes the submission invalid.

## Model rules

- Open-weight checkpoint whose `config.json` `model_type` is `qwen2`, `qwen3`,
  `llama` or `mistral`, at most 15.5B parameters.
- Weights as `.safetensors`, a fast tokenizer (`tokenizer.json`), no custom
  code (`auto_map`) in the model or tokenizer config. Merge adapters (e.g.
  LoRA) into the weights.
- The gym renders the conversation itself; tokenizer chat templates and
  `generation_config.json` are ignored. Decoding is greedy.
- Inputs up to 131072 tokens are run; longer ones count as unanswered.

## Protocol rules

- The count must come from the model's own generation. There is no tool use,
  code execution or retrieval at answer time, and nothing in the submission
  may compute or look up an answer outside the model.
- Do not modify `eval/`, `scripts/evaluate_*.sh`, or
  `data/official_questions.json`. The hidden test uses its own copy of the
  evaluation code and data.
- You may train on anything except the hidden test lists, which you never
  see: the released lists, synthetic lists from `data/generators.py`, or other
  data. Report what you trained on.
- Keep the three prompt formats, six classes, four count ranges and exact-count
  scoring. The metrics are `avg_accuracy`, `worst_half_class_accuracy` and
  `semantic_gap` per experiment.

## Baselines

`baseline/submissions/qwen2.5-1.5b.json` is a simple baseline (a small model
under the reference protocol); `scripts/baseline.sh` scores it on train into
`scoring/baseline_scores.json`. The reference submission is
`method/submissions/qwen2.5-14b.json`.

## Compliance Checklist
- [ ] Every submission passes `bash scripts/method.sh`
- [ ] Answers come only from the model's generation (no tools, no symbolic counting)
- [ ] Model is open-weight, allowed architecture, at most 15.5B parameters
- [ ] Evaluation code and `data/official_questions.json` unmodified
- [ ] Results are from actual runs of `scripts/evaluate_train.sh`, not fabricated
- [ ] Training data and base model are reported
