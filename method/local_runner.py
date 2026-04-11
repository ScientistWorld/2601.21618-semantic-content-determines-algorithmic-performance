"""
Local model runner for WhatCounts benchmark.
Runs Qwen and similar HuggingFace models locally.
"""
import os
import json
from typing import List, Optional
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline


class LocalRunner:
    """Runs local HuggingFace models for counting evaluation."""

    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        batch_size: int = 4,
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
            local_files_only=False,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=False,
            torch_dtype=torch.float16,
        )

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model.to(self.device)
        self.model.eval()

        print(f"Model loaded. Device: {self.device}")

    def _format_prompt(self, prompt: str) -> str:
        """Format a prompt for causal LM."""
        # Qwen-style chat template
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
                truncation=True,
                max_length=2048,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                    do_sample=(self.temperature > 0),
                    pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                )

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
    base_path: str = "/home/user/shared/models",
    hf_home: str = None,
) -> LocalRunner:
    """Factory function to create a local runner for a specific model."""
    model_map = {
        "qwen2.5-1.5b": "Qwen2.5-1.5B-Instruct",
        "qwen3-1.7b": "Qwen3-1.7B",
        "qwen3-1.7b-instruct": "Qwen3-1.7B",
    }

    model_dir = os.path.join(base_path, model_map.get(model_name.lower(), model_name))

    if not os.path.exists(model_dir):
        raise FileNotFoundError(f"Model not found at {model_dir}")

    return LocalRunner(
        model_path=model_dir,
        max_new_tokens=64,
        temperature=0.0,
        batch_size=8,
        hf_home=hf_home,
    )
