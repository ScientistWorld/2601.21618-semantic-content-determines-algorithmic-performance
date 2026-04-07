"""
API-based model runner for WhatCounts benchmark.
Handles MiniMax API (Anthropic-compatible) and other API models.
"""
import json
import os
import time
import re
from typing import List, Dict, Any, Optional

import requests


class APIRunner:
    """Generic API runner for chat completion models."""

    def __init__(
        self,
        model_name: str,
        api_key: str,
        base_url: str = "https://api.minimax.io/anthropic/v1/messages",
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_retries: int = 3,
        retry_delay: float = 5.0,
    ):
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def _make_request(self, prompt: str) -> Dict[str, Any]:
        """Make a single API request and return the response."""
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

        payload = {
            "model": self.model_name,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "user", "content": prompt}
            ],
        }

        if self.temperature > 0:
            payload["temperature"] = self.temperature
        if self.top_p < 1.0:
            payload["top_p"] = self.top_p

        for attempt in range(self.max_retries):
            try:
                resp = requests.post(
                    self.base_url,
                    headers=headers,
                    json=payload,
                    timeout=120,
                )
                if resp.status_code == 200:
                    return resp.json()
                elif resp.status_code == 429:
                    # Rate limited — wait and retry
                    time.sleep(self.retry_delay * (attempt + 1))
                    continue
                else:
                    return {"error": resp.text, "status_code": resp.status_code}
            except Exception as e:
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                    continue
                return {"error": str(e)}

        return {"error": "Max retries exceeded"}

    def _extract_text(self, response: Dict[str, Any]) -> str:
        """Extract the text content from an API response."""
        if "error" in response:
            return f"ERROR: {response['error']}"

        content = response.get("content", [])
        if not content:
            # Try to get raw content
            if "type" in response and response["type"] == "message":
                parts = []
                for block in response.get("content", []):
                    if isinstance(block, dict):
                        if block.get("type") == "text":
                            parts.append(block.get("text", ""))
                        elif block.get("type") == "thinking":
                            # Include thinking content for debugging
                            thinking = block.get("thinking", "")
                            # Extract numbers from thinking
                            parts.append(f"[thinking: {thinking[:200]}...]")
                return " ".join(parts) if parts else ""

        texts = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    texts.append(block.get("text", ""))
                elif block.get("type") == "thinking":
                    thinking = block.get("thinking", "")
                    texts.append(f"[thinking: {thinking[:200]}...]")

        return " ".join(texts) if texts else ""

    def run(self, prompts: List[str], batch_size: int = 10) -> List[str]:
        """
        Run the model on a list of prompts.

        Args:
            prompts: List of prompt strings.
            batch_size: Number of prompts to process in a batch.

        Returns:
            List of response text strings.
        """
        responses = []
        for i, prompt in enumerate(prompts):
            if i > 0 and i % 50 == 0:
                print(f"  Processed {i}/{len(prompts)} prompts...")

            resp = self._make_request(prompt)
            text = self._extract_text(resp)
            responses.append(text)

        return responses


def create_api_runner(
    model_name: str,
    api_key: Optional[str] = None,
) -> APIRunner:
    """
    Factory function to create an API runner for a specific model.

    Model-specific settings based on the paper's Table C.1:
    - o3: temperature=1.0, top_p=1.0, max_tokens=100000
    - Claude: temperature=0.0, top_p=1.0, max_tokens=64000
    - DeepSeek: temperature=0.6, top_p=0.95, max_tokens=128000
    - Kimi: temperature=0.6, top_p=1.0, max_tokens=16000
    """
    if api_key is None:
        api_key = os.environ.get("ANTHROPIC_AUTH_TOKEN", "")

    settings = {
        "o3": {"temperature": 1.0, "top_p": 1.0, "max_tokens": 100000},
        "claude-sonnet-4": {"temperature": 0.0, "top_p": 1.0, "max_tokens": 64000},
        "deepseek-v3": {"temperature": 0.6, "top_p": 0.95, "max_tokens": 128000},
        "kimi-k2": {"temperature": 0.6, "top_p": 1.0, "max_tokens": 16000},
        # MiniMax fallback
        "MiniMax-M2.7": {"temperature": 0.0, "top_p": 1.0, "max_tokens": 512},
        "MiniMax-M2.7-32K": {"temperature": 0.0, "top_p": 1.0, "max_tokens": 512},
    }

    model_settings = settings.get(model_name, {"temperature": 0.0, "top_p": 1.0, "max_tokens": 256})

    return APIRunner(
        model_name=model_name,
        api_key=api_key,
        **model_settings
    )
