"""Context memory: decides which past turns the model sees under a token budget."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from arc_agi_memory_research.tokens import Message, TokenCounter


@dataclass(frozen=True)
class Turn:
    """One observation and the model's reply to it."""

    observation: Message
    response: Message
    tokens: int


@dataclass(frozen=True)
class ContextWindow:
    """Messages sent to the model plus what fit in them."""

    messages: list[Message]
    prompt_tokens: int
    past_turns: int
    over_budget: bool


class Memory(ABC):
    """Builds the model context from past turns."""

    @abstractmethod
    def reset(self) -> None: ...

    @abstractmethod
    def record(self, observation: Message, response: Message) -> None: ...

    @abstractmethod
    def build(self, system: Message, current: Message) -> ContextWindow: ...


class SlidingWindowMemory(Memory):
    """Drops the oldest turns once the budget is exceeded.

    Eviction trims the window down to `refill_fraction` of the budget in one go, so the
    prompt prefix stays unchanged for many steps and the server's prefix cache stays valid.
    """

    def __init__(
        self, counter: TokenCounter, budget_tokens: int, refill_fraction: float = 1.0
    ) -> None:
        self._counter = counter
        self._budget_tokens = budget_tokens
        self._refill_tokens = int(budget_tokens * refill_fraction)
        self._turns: list[Turn] = []
        self._start = 0

    def reset(self) -> None:
        self._turns = []
        self._start = 0

    def record(self, observation: Message, response: Message) -> None:
        tokens = self._counter.count_message(observation) + self._counter.count_message(response)
        self._turns.append(Turn(observation, response, tokens))

    def build(self, system: Message, current: Message) -> ContextWindow:
        fixed = self._counter.count_message(system) + self._counter.count_message(current)
        if fixed + self._window_tokens() > self._budget_tokens:
            self._evict(self._refill_tokens - fixed)
        kept = self._turns[self._start :]
        used = fixed + self._window_tokens()
        history = [m for turn in kept for m in (turn.observation, turn.response)]
        return ContextWindow(
            messages=[system, *history, current],
            prompt_tokens=used,
            past_turns=len(kept),
            over_budget=used > self._budget_tokens,
        )

    def _window_tokens(self) -> int:
        return sum(turn.tokens for turn in self._turns[self._start :])

    def _evict(self, target_tokens: int) -> None:
        while self._start < len(self._turns) and self._window_tokens() > target_tokens:
            self._start += 1
