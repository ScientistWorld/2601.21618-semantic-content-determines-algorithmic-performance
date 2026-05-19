"""Local HuggingFace model runner for WhatCounts."""
import os
from typing import List, Optional

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_DOWNLOADS_DIR = os.path.join(_REPO_ROOT, "data", "downloads")


class LocalRunner:
    """Runs local HuggingFace models for counting evaluation."""

    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        max_new_tokens: int = 32,
        max_input_tokens: int | None = None,
        temperature: float = 0.0,
        batch_size: int = 1,
        hf_home: str = None,
    ):
        """
        Initialize the local model runner.

        Args:
            model_path: Path to the local model directory.
            device: Device to run on ("auto", "cuda", "cpu").
            max_new_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            batch_size: Batch size for processing.
            hf_home: Path to HuggingFace cache directory.
        """
        self.model_path = model_path
        self.max_new_tokens = max_new_tokens
        self.max_input_tokens = max_input_tokens or int(os.environ.get("MAX_INPUT_TOKENS", "131072"))
        self.temperature = temperature
        self.batch_size = batch_size

        # Set HF cache path if provided
        if hf_home:
            import os
            os.environ["HF_HOME"] = hf_home
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

        print(f"Loading model from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True,
        )
        config = AutoConfig.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True,
        )
        self._configure_long_context(config)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            config=config,
            local_files_only=True,
            trust_remote_code=True,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model.to(self.device)
        self.model.eval()
        # Qwen instruct checkpoints ship sampling defaults in generation_config.
        # The paper evaluation uses deterministic decoding, so clear those
        # defaults to avoid warnings and accidental sampling drift.
        self.model.generation_config.do_sample = False
        self.model.generation_config.temperature = None
        self.model.generation_config.top_p = 1.0
        self.model.generation_config.top_k = None

        print(f"Model loaded. Device: {self.device}")

    def _configure_long_context(self, config) -> None:
        """Enable supported long-context settings or fail before truncation.

        The paper's largest WhatCounts lists can exceed the default 32k context
        of Qwen2.5 checkpoints, especially for chemicals. Qwen2.5 supports YaRN
        rotary scaling for longer contexts; use it explicitly instead of
        silently dropping list items during tokenization.
        """
        configured_limit = getattr(config, "max_position_embeddings", None)
        model_type = str(getattr(config, "model_type", "")).lower()
        if configured_limit and self.max_input_tokens <= configured_limit:
            return

        if model_type == "qwen2":
            original_limit = int(configured_limit or 32768)
            factor = max(1.0, self.max_input_tokens / original_limit)
            config.rope_scaling = {
                "type": "yarn",
                "factor": factor,
                "original_max_position_embeddings": original_limit,
            }
            config.max_position_embeddings = self.max_input_tokens
            print(
                "Enabled Qwen2.5 YaRN long-context scaling: "
                f"{original_limit} -> {self.max_input_tokens} tokens"
            )
            return

        if configured_limit:
            self.max_input_tokens = configured_limit

    def _format_prompt(self, prompt: str) -> str:
        """Format a prompt for causal LM."""
        messages = [{"role": "user", "content": prompt}]
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

    def run(self, prompts: List[str], batch_size: Optional[int] = None) -> List[str]:
        """
        Run the model on a list of prompts.

        Args:
            prompts: List of prompt strings.
            batch_size: Batch size (defaults to self.batch_size).

        Returns:
            List of response text strings.
        """
        if batch_size is None:
            batch_size = self.batch_size

        responses = []

        for i in range(0, len(prompts), batch_size):
            batch = prompts[i:i+batch_size]
            formatted = [self._format_prompt(p) for p in batch]

            inputs = self.tokenizer(
                formatted,
                return_tensors="pt",
                padding=True,
                truncation=False,
            )
            if inputs["input_ids"].shape[1] > self.max_input_tokens:
                raise ValueError(
                    "Prompt exceeds configured model context without truncation: "
                    f"{inputs['input_ids'].shape[1]} tokens > {self.max_input_tokens}. "
                    "Use a longer-context model or reduce the scored count ranges."
                )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                generate_kwargs = {
                    "max_new_tokens": self.max_new_tokens,
                    "do_sample": self.temperature > 0,
                    "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                }
                if self.temperature > 0:
                    generate_kwargs["temperature"] = self.temperature
                outputs = self.model.generate(**inputs, **generate_kwargs)

            # Decode responses (remove input part)
            for j, output in enumerate(outputs):
                input_len = inputs["attention_mask"][j].sum().item()
                response_ids = output[input_len:]
                response_text = self.tokenizer.decode(response_ids, skip_special_tokens=True)
                responses.append(response_text.strip())

            if (i // batch_size + 1) % 10 == 0:
                print(f"  Processed {min(i+batch_size, len(prompts))}/{len(prompts)} prompts...")

        return responses


def create_local_runner(
    model_name: str,
    base_path: str = _DEFAULT_DOWNLOADS_DIR,
    hf_home: str = None,
) -> LocalRunner:
    """Factory function to create a local runner for a specific model."""
    model_map = {
        "qwen2.5-1.5b": "Qwen2.5-1.5B-Instruct",
        "qwen2.5-7b": "Qwen2.5-7B-Instruct",
        "qwen2.5-7b-instruct": "Qwen2.5-7B-Instruct",
        "qwen2.5-14b": "Qwen2.5-14B-Instruct",
        "qwen2.5-14b-instruct": "Qwen2.5-14B-Instruct",
        "qwen3-1.7b": "Qwen3-1.7B",
        "qwen3-1.7b-instruct": "Qwen3-1.7B",
    }

    model_dir = os.path.join(base_path, model_map.get(model_name.lower(), model_name))

    if not os.path.exists(model_dir):
        raise FileNotFoundError(f"Model not found at {model_dir}")

    return LocalRunner(
        model_path=model_dir,
        max_new_tokens=32,
        temperature=0.0,
        batch_size=1,
        hf_home=hf_home,
    )
