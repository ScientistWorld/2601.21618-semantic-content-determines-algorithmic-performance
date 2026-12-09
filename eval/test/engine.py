"""Gym-owned LLM inference harness for WhatCounts (hidden-test copy).

A submission is a JSON spec naming a local Hugging Face checkpoint plus a
static prompt wrapper. The gym renders every list itself, runs greedy
decoding under fixed limits and returns the raw text. No code from the
submission runs: custom modelling code, pickled weights and tokenizer chat
templates are never used. ``eval/train/engine.py`` is an independent copy
with identical behaviour.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import struct

HARNESS_VERSION = "whatcounts-harness-v1"
ALLOWED_MODEL_TYPES = ("qwen2", "qwen3", "llama", "mistral")
MAX_PARAMETERS = 15_500_000_000
MAX_NEW_TOKENS_CAP = 256
MAX_CONTEXT_TOKENS = 131072
MAX_STATIC_TEXT_CHARS = 8000
MAX_SPEC_BYTES = 65536
TEMPLATES = ("chatml", "raw")
ROPE_POLICIES = ("dynamic", "static", "config")
DTYPES = ("float16", "bfloat16")
PLACEHOLDER = "{prompt}"
SPEC_DEFAULTS = {
    "template": "chatml",
    "system_prompt": None,
    "user_template": PLACEHOLDER,
    "assistant_prefix": "",
    "max_new_tokens": 32,
    "repetition_penalty": 1.0,
    "rope_policy": "dynamic",
    "dtype": "float16",
}
SPEC_KEYS = set(SPEC_DEFAULTS) | {"model_path", "description"}
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_EOS_CANDIDATES = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "</s>")


class SpecError(ValueError):
    """The submission breaks the interface; it is scored as a failed run."""


class HarnessUnavailable(RuntimeError):
    """The machine cannot run the harness (e.g. no GPU); not the method's fault."""


def method_name(path: str) -> tuple[str, bool]:
    """Return (results key, valid) for a spec file path."""
    stem = os.path.splitext(os.path.basename(path))[0]
    if NAME_RE.match(stem):
        return stem, True
    clean = re.sub(r"[^A-Za-z0-9._-]", "_", stem)[:56].lstrip("._-") or "unnamed"
    return f"invalid_{clean}", False


def load_spec(path: str, root: str) -> dict:
    """Read and validate a submission spec. Raises SpecError."""
    if not os.path.isfile(path):
        raise SpecError("spec is not a regular file")
    if os.path.getsize(path) > MAX_SPEC_BYTES:
        raise SpecError(f"spec file larger than {MAX_SPEC_BYTES} bytes")
    try:
        with open(path, encoding="utf-8") as handle:
            raw = json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SpecError(f"spec is not valid JSON: {exc}") from None
    if not isinstance(raw, dict):
        raise SpecError("spec must be a JSON object")
    unknown = sorted(set(raw) - SPEC_KEYS)
    if unknown:
        raise SpecError(f"unknown spec fields {unknown}; allowed: {sorted(SPEC_KEYS)}")
    model_path = raw.get("model_path")
    if not isinstance(model_path, str) or not model_path.strip():
        raise SpecError("model_path must be a non-empty string")

    spec = dict(SPEC_DEFAULTS)
    spec.update({k: v for k, v in raw.items() if k not in ("description", "model_path")})
    if spec["template"] not in TEMPLATES:
        raise SpecError(f"template must be one of {TEMPLATES}")
    if spec["rope_policy"] not in ROPE_POLICIES:
        raise SpecError(f"rope_policy must be one of {ROPE_POLICIES}")
    if spec["dtype"] not in DTYPES:
        raise SpecError(f"dtype must be one of {DTYPES}")
    if spec["system_prompt"] is not None and not isinstance(spec["system_prompt"], str):
        raise SpecError("system_prompt must be a string or null")
    for key in ("user_template", "assistant_prefix"):
        if not isinstance(spec[key], str):
            raise SpecError(f"{key} must be a string")
    if spec["user_template"].count(PLACEHOLDER) != 1:
        raise SpecError(f"user_template must contain {PLACEHOLDER} exactly once")
    static_chars = (
        len(spec["system_prompt"] or "")
        + len(spec["user_template"]) - len(PLACEHOLDER)
        + len(spec["assistant_prefix"])
    )
    if static_chars > MAX_STATIC_TEXT_CHARS:
        raise SpecError(f"static prompt text exceeds {MAX_STATIC_TEXT_CHARS} characters")
    budget = spec["max_new_tokens"]
    if isinstance(budget, bool) or not isinstance(budget, int) or not 1 <= budget <= MAX_NEW_TOKENS_CAP:
        raise SpecError(f"max_new_tokens must be an integer in [1, {MAX_NEW_TOKENS_CAP}]")
    penalty = spec["repetition_penalty"]
    if isinstance(penalty, bool) or not isinstance(penalty, (int, float)) or not 1.0 <= penalty <= 1.5:
        raise SpecError("repetition_penalty must be a number in [1.0, 1.5]")
    spec["repetition_penalty"] = float(penalty)

    model_dir = model_path if os.path.isabs(model_path) else os.path.join(root, model_path)
    model_dir = os.path.realpath(model_dir)
    if not os.path.isdir(model_dir):
        raise SpecError(f"model_path {model_path!r} is not a directory")
    spec["model_dir"] = model_dir
    return spec


def _safetensors_numel(path: str) -> int:
    with open(path, "rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        if header_len <= 0 or header_len > 200_000_000:
            raise SpecError(f"{os.path.basename(path)}: malformed safetensors header")
        header = json.loads(handle.read(header_len))
    total = 0
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        total += math.prod(int(d) for d in entry.get("shape", []))
    return total


def check_model_dir(model_dir: str) -> dict:
    """Static checks before any weight is loaded. Raises SpecError."""
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(config_path):
        raise SpecError("model directory has no config.json")
    with open(config_path, encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise SpecError("config.json must be a JSON object")
    if "auto_map" in config:
        raise SpecError("custom model code (auto_map) is not allowed")
    model_type = str(config.get("model_type", "")).lower()
    if model_type not in ALLOWED_MODEL_TYPES:
        raise SpecError(f"model_type {model_type!r} not in {ALLOWED_MODEL_TYPES}")
    tok_config_path = os.path.join(model_dir, "tokenizer_config.json")
    if os.path.isfile(tok_config_path):
        with open(tok_config_path, encoding="utf-8") as handle:
            tok_config = json.load(handle)
        if isinstance(tok_config, dict) and "auto_map" in tok_config:
            raise SpecError("custom tokenizer code (auto_map) is not allowed")
    if not os.path.isfile(os.path.join(model_dir, "tokenizer.json")):
        raise SpecError("a fast tokenizer (tokenizer.json) is required")
    weights = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
    if not weights:
        raise SpecError("weights must be stored as .safetensors files")
    parameters = sum(_safetensors_numel(os.path.join(model_dir, w)) for w in weights)
    if parameters <= 0:
        raise SpecError("checkpoint holds no parameters")
    if parameters > MAX_PARAMETERS:
        raise SpecError(f"{parameters} parameters exceed the cap of {MAX_PARAMETERS}")
    return {
        "model_type": model_type,
        "parameters": parameters,
        "native_context": int(config.get("max_position_embeddings") or 0),
    }


def fingerprint(spec: dict) -> str:
    """Identify (spec, checkpoint files) for the generation cache."""
    digest = hashlib.sha256(HARNESS_VERSION.encode())
    digest.update(json.dumps({k: spec[k] for k in sorted(SPEC_DEFAULTS)}, sort_keys=True).encode())
    model_dir = spec["model_dir"]
    for name in sorted(os.listdir(model_dir)):
        path = os.path.join(model_dir, name)
        if os.path.isfile(path):
            stat = os.stat(path)
            digest.update(f"{name}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()[:32]


def render(spec: dict, prompt: str) -> str:
    """Wrap a gym-rendered prompt in the submission's static text."""
    user = spec["user_template"].replace(PLACEHOLDER, prompt)
    system = spec["system_prompt"]
    prefix = spec["assistant_prefix"]
    if spec["template"] == "chatml":
        head = f"<|im_start|>system\n{system}<|im_end|>\n" if system is not None else ""
        return f"{head}<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{prefix}"
    head = f"{system}\n\n" if system else ""
    return f"{head}{user}{prefix}"


class Engine:
    """Loads one checkpoint and answers prompts with greedy decoding."""

    def __init__(self, spec: dict, device: str):
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise HarnessUnavailable("the WhatCounts harness needs a CUDA GPU")
        self.torch = torch
        self.spec = spec
        self.device = device
        model_dir = spec["model_dir"]
        info = check_model_dir(model_dir)

        self.tok = AutoTokenizer.from_pretrained(
            model_dir, local_files_only=True, trust_remote_code=False, use_fast=True
        )
        if not getattr(self.tok, "is_fast", False):
            raise SpecError("tokenizer must load as a fast tokenizer")
        config = AutoConfig.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
        if str(config.model_type).lower() != info["model_type"]:
            raise SpecError("config model_type changed while loading")

        native = int(getattr(config, "max_position_embeddings", 0) or 0)
        self.native = native
        self.swap_rope = False
        load_config = config
        has_scaling = bool(getattr(config, "rope_scaling", None))
        if spec["rope_policy"] in ("dynamic", "static") and not has_scaling and 0 < native < MAX_CONTEXT_TOKENS:
            load_config = copy.deepcopy(config)
            load_config.rope_scaling = {
                "rope_type": "yarn",
                "type": "yarn",
                "factor": MAX_CONTEXT_TOKENS / native,
                "original_max_position_embeddings": native,
            }
            load_config.max_position_embeddings = MAX_CONTEXT_TOKENS
            self.swap_rope = spec["rope_policy"] == "dynamic"

        dtype = torch.float16 if spec["dtype"] == "float16" else torch.bfloat16
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            config=load_config,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            torch_dtype=dtype,
        )
        n_params = sum(p.numel() for p in self.model.parameters())
        if n_params > MAX_PARAMETERS:
            raise SpecError(f"{n_params} parameters exceed the cap of {MAX_PARAMETERS}")
        self.model.to(device)
        self.model.eval()
        if self.swap_rope:
            # Native rotary embedding for prompts that fit the native context,
            # YaRN-scaled embedding only for longer ones.
            self.long_rope = self.model.model.rotary_emb
            self.short_rope = type(self.long_rope)(config=config, device=device)

        if spec["template"] == "chatml":
            for marker in ("<|im_start|>", "<|im_end|>"):
                token_id = self.tok.convert_tokens_to_ids(marker)
                if not isinstance(token_id, int) or token_id < 0 or token_id == self.tok.unk_token_id:
                    raise SpecError(f"chatml template needs the {marker} token in the vocabulary")
        eos_ids: set[int] = set()
        for token in (self.tok.eos_token, *_EOS_CANDIDATES):
            if not token:
                continue
            token_id = self.tok.convert_tokens_to_ids(token)
            if isinstance(token_id, int) and token_id >= 0 and token_id != self.tok.unk_token_id:
                eos_ids.add(token_id)
        config_eos = getattr(config, "eos_token_id", None)
        for token_id in (config_eos if isinstance(config_eos, (list, tuple)) else [config_eos]):
            if isinstance(token_id, int) and token_id >= 0:
                eos_ids.add(token_id)
        if not eos_ids:
            raise SpecError("no end-of-sequence token found")
        pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else min(eos_ids)
        self.gen_config = GenerationConfig(
            do_sample=False,
            num_beams=1,
            max_new_tokens=spec["max_new_tokens"],
            repetition_penalty=spec["repetition_penalty"],
            eos_token_id=sorted(eos_ids),
            pad_token_id=pad_id,
            temperature=None,
            top_p=None,
            top_k=None,
        )
        self.model.generation_config = copy.deepcopy(self.gen_config)
        self.info = dict(info, parameters_loaded=n_params)

    def generate(self, prompt: str) -> str:
        torch = self.torch
        text = render(self.spec, prompt)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=self.spec["template"] == "raw")
        input_ids = enc["input_ids"]
        n_tokens = int(input_ids.shape[1])
        budget = self.spec["max_new_tokens"]
        if n_tokens + budget > MAX_CONTEXT_TOKENS:
            return ""
        if self.swap_rope:
            long_input = n_tokens + budget > self.native
            self.model.model.rotary_emb = self.long_rope if long_input else self.short_rope
        input_ids = input_ids.to(self.device)
        with torch.no_grad():
            output = self.model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                generation_config=self.gen_config,
            )
        continuation = self.tok.decode(output[0, n_tokens:], skip_special_tokens=True)
        return (self.spec["assistant_prefix"] + continuation).strip()

    def close(self) -> None:
        del self.model
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
