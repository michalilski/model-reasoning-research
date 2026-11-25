"""Chat-model clients: any OpenAI-compatible server, plus a random policy for smoke tests."""

import os
import random
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from arc_agi_memory_research.prompts import AVAILABLE_ACTIONS_PREFIX, ENCODER_MARKER
from arc_agi_memory_research.tokens import Message, Usage

DEFAULT_ENCODER = """```python
from collections import Counter


def encode(grid):
    cells = [(x, y, c) for y, row in enumerate(grid) for x, c in enumerate(row)]
    background = Counter(c for _, _, c in cells).most_common(1)[0][0]
    boxes = {}
    for x, y, c in cells:
        if c != background:
            x0, y0, x1, y1 = boxes.get(c, (x, y, x, y))
            boxes[c] = (min(x0, x), min(y0, y), max(x1, x), max(y1, y))
    parts = [f"color {c}: x {b[0]}-{b[2]}, y {b[1]}-{b[3]}" for c, b in sorted(boxes.items())]
    return f"background {background}; " + "; ".join(parts)
```"""


@dataclass(frozen=True)
class LLMResponse:
    """Model text with server-reported usage when available."""

    text: str
    reported_usage: Usage | None
    latency_s: float


class LLMClient(ABC):
    """Single-turn chat completion over a list of messages."""

    @abstractmethod
    def complete(self, messages: list[Message]) -> LLMResponse: ...


class OpenAICompatibleClient(LLMClient):
    """Works with vLLM, SGLang, llama.cpp, LM Studio, Ollama and hosted OpenAI-style APIs."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str,
        temperature: float,
        max_tokens: int,
        seed: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self._client = OpenAI(base_url=base_url, api_key=os.getenv(api_key_env, "EMPTY"))
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._seed = seed
        self._extra_body = extra_body or {}

    def complete(self, messages: list[Message]) -> LLMResponse:
        start = time.perf_counter()
        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            seed=self._seed,
            extra_body=self._extra_body,
        )
        usage = response.usage
        reported = Usage(usage.prompt_tokens, usage.completion_tokens) if usage else None
        text = response.choices[0].message.content or ""
        return LLMResponse(text, reported, time.perf_counter() - start)


class RandomPolicyClient(LLMClient):
    """Model-free stand-in that picks a random legal action; used to smoke-test the pipeline."""

    ACTIONS_LINE = re.compile(re.escape(AVAILABLE_ACTIONS_PREFIX) + r"\s*(.+)")

    def __init__(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def complete(self, messages: list[Message]) -> LLMResponse:
        prompt = self._last_user_text(messages)
        if ENCODER_MARKER in prompt:
            return LLMResponse(DEFAULT_ENCODER, None, 0.0)
        match = self.ACTIONS_LINE.search(prompt)
        names = [n for n in (match.group(1).split() if match else []) if n != "RESET"]
        action = self._rng.choice(names or ["ACTION1"])
        if action == "ACTION6":
            action += f" {self._rng.randrange(64)} {self._rng.randrange(64)}"
        return LLMResponse(f"THOUGHT: random exploration.\nACTION: {action}", None, 0.0)

    @staticmethod
    def _last_user_text(messages: list[Message]) -> str:
        content = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        if isinstance(content, str):
            return content
        return "\n".join(p["text"] for p in content if p["type"] == "text")
