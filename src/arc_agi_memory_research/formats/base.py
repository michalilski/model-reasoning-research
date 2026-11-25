"""Board representation interface (RQ1)."""

from abc import ABC, abstractmethod
from typing import Any

from arc_agi_memory_research.observation import Observation
from arc_agi_memory_research.tokens import Usage

ContentParts = list[dict[str, Any]]


def text_part(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


class BoardFormat(ABC):
    """Turns an observation into message content parts for the model."""

    name: str = ""
    description: str = ""

    def reset(self) -> None:
        """Clear per-episode state."""

    def drain_overhead(self) -> Usage:
        """Return and clear tokens this format spent on its own model calls."""
        return Usage()

    @abstractmethod
    def render(self, obs: Observation, previous: Observation | None) -> ContentParts: ...
