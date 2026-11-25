"""Agent actions and parsing them from model output."""

import re
from dataclasses import dataclass

from arcengine import GameAction

GRID_SIZE = 64
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class AgentAction:
    """A game action with optional click coordinates."""

    action: GameAction
    x: int = 0
    y: int = 0

    def data(self) -> dict[str, int] | None:
        return {"x": self.x, "y": self.y} if self.action.is_complex() else None

    def __str__(self) -> str:
        if self.action.is_complex():
            return f"{self.action.name} {self.x} {self.y}"
        return self.action.name


def strip_reasoning(text: str) -> str:
    """Remove <think> blocks emitted by reasoning models."""
    return THINK_BLOCK.sub("", text).strip()


class ActionParser:
    """Extracts the last `ACTION: ...` line from a model response."""

    PATTERN = re.compile(r"ACTION\s*:\s*(RESET|ACTION[1-7])(?:\s+(\d+)[\s,]+(\d+))?", re.I)

    def parse(self, text: str, available: tuple[GameAction, ...]) -> AgentAction | None:
        matches = self.PATTERN.findall(strip_reasoning(text))
        if not matches:
            return None
        name, x, y = matches[-1]
        action = GameAction.from_name(name)
        if action is not GameAction.RESET and action not in available:
            return None
        if not action.is_complex():
            return AgentAction(action)
        if not x or not y or int(x) >= GRID_SIZE or int(y) >= GRID_SIZE:
            return None
        return AgentAction(action, int(x), int(y))
