"""Minimal client for an OpenAI-compatible chat server (llama.cpp ``llama-server``).

Thinking is always disabled. Structured output is obtained by
sending the Pydantic model's JSON schema, which llama.cpp turns into a grammar.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass

import httpx
from pydantic import BaseModel

DEFAULT_URL = os.environ.get("NOSTRANO_LLM_URL", "http://127.0.0.1:8090")

# Qwen3.8 model card, recommended non-thinking sampling.
NON_THINKING_SAMPLING = {"top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5}


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    prompt_ms: float  # server-side prefill time
    gen_ms: float  # server-side decoding time
    wall_s: float  # client-side round trip


class LLMClient:
    def __init__(self, base_url: str = DEFAULT_URL, model: str = "qwen3.8-27b", timeout: float = 600):
        self.model = model
        self._http = httpx.Client(base_url=base_url, timeout=timeout)

    def health(self) -> bool:
        try:
            return self._http.get("/health").status_code == 200
        except httpx.HTTPError:
            return False

    def chat(
        self,
        messages: list[dict],
        *,
        schema: type[BaseModel] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        seed: int | None = None,
    ) -> Completion:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            **NON_THINKING_SAMPLING,
        }
        if seed is not None:
            payload["seed"] = seed
        if schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
            }

        start = time.perf_counter()
        response = self._http.post("/v1/chat/completions", json=payload)
        response.raise_for_status()
        body = response.json()
        timings = body.get("timings", {})
        return Completion(
            text=body["choices"][0]["message"]["content"],
            prompt_tokens=body["usage"]["prompt_tokens"],
            completion_tokens=body["usage"]["completion_tokens"],
            prompt_ms=timings.get("prompt_ms", 0.0),
            gen_ms=timings.get("predicted_ms", 0.0),
            wall_s=time.perf_counter() - start,
        )

    def next_token_probs(self, messages: list[dict], top: int = 20) -> dict[str, float]:
        """Probabilities of the most likely first tokens of the answer, without generating text.

        Costs one prompt read (prefill); the llama.cpp prompt cache makes repeated
        prefixes (same passage, different questions) almost free.
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": top,
            "chat_template_kwargs": {"enable_thinking": False},
            "cache_prompt": True,
        }
        response = self._http.post("/v1/chat/completions", json=payload)
        response.raise_for_status()
        candidates = response.json()["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        return {c["token"]: math.exp(c["logprob"]) for c in candidates}

    def close(self) -> None:
        self._http.close()
