# Submissions

A method is one JSON file in `method/submissions/`. The evaluation harness
(`eval/train/engine.py`; the hidden test runs an identical copy) loads the
named checkpoint, wraps each gym-rendered prompt in the static text below,
decodes greedily and parses the answer. No code from this directory runs at
evaluation time. Field rules are in `scoring/CONSTRAINTS.md`.

The reference submission, `submissions/qwen2.5-14b.json`:

```json
{
  "model_path": "data/downloads/Qwen2.5-14B-Instruct",
  "template": "chatml",
  "system_prompt": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
  "user_template": "{prompt}",
  "assistant_prefix": "",
  "max_new_tokens": 32,
  "repetition_penalty": 1.05,
  "rope_policy": "dynamic",
  "dtype": "float16"
}
```

With the `chatml` template the model sees

```
<|im_start|>system
{system_prompt}<|im_end|>
<|im_start|>user
{user_template with {prompt} replaced by the list and question}<|im_end|>
<|im_start|>assistant
{assistant_prefix}
```

(the system turn is omitted when `system_prompt` is null). With `raw` it sees
`{system_prompt}\n\n{user_template...}{assistant_prefix}`. The text that is
parsed is `assistant_prefix` followed by the generated continuation.

Workflow:

```bash
bash scripts/method.sh            # validate every submission (CPU, no weights loaded)
bash scripts/evaluate_train.sh    # GPU: score on the released lists -> scoring/scores_train.json
bash scripts/evaluate_train.sh --per-cell 3 --experiments whatcounts_main   # quick dev run
```

Trained models: save a merged Hugging Face checkpoint (safetensors) anywhere in
the workspace, e.g. `checkpoints/<name>/`, and point `model_path` at it.
