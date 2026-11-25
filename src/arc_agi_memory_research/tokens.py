"""Token accounting shared by memory budgeting and metrics."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from tokenizers import Tokenizer

Message = dict[str, Any]
MESSAGE_OVERHEAD_TOKENS = 4


@dataclass(frozen=True)
class Usage:
    """Prompt and completion token counts."""

    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.prompt_tokens + other.prompt_tokens,
            self.completion_tokens + other.completion_tokens,
        )


class TokenCounter(ABC):
    """Counts tokens of text, content parts and chat messages."""

    def __init__(self, image_tokens: int) -> None:
        self._image_tokens = image_tokens

    @abstractmethod
    def count(self, text: str) -> int: ...

    def count_parts(self, parts: list[dict[str, Any]]) -> int:
        return sum(
            self.count(p["text"]) if p["type"] == "text" else self._image_tokens for p in parts
        )

    def count_message(self, message: Message) -> int:
        content = message["content"]
        body = self.count(content) if isinstance(content, str) else self.count_parts(content)
        return body + MESSAGE_OVERHEAD_TOKENS

    def count_messages(self, messages: list[Message]) -> int:
        return sum(self.count_message(m) for m in messages)


class HFTokenCounter(TokenCounter):
    """Exact counts with a Hugging Face tokenizer."""

    def __init__(self, tokenizer_name: str, image_tokens: int) -> None:
        super().__init__(image_tokens)
        self._tokenizer = Tokenizer.from_pretrained(tokenizer_name)

    def count(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)


class ApproxTokenCounter(TokenCounter):
    """Offline fallback: about four characters per token."""

    def count(self, text: str) -> int:
        return (len(text) + 3) // 4
