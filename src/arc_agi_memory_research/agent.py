"""The agent: board format + memory + model + action parsing."""

import random
from dataclasses import dataclass

from arc_agi_memory_research.actions import GRID_SIZE, ActionParser, AgentAction, strip_reasoning
from arc_agi_memory_research.formats import BoardFormat
from arc_agi_memory_research.llm import LLMClient
from arc_agi_memory_research.memory import ContextWindow, Memory
from arc_agi_memory_research.observation import Observation
from arc_agi_memory_research.prompts import (
    assistant_message,
    describe_action,
    observation_message,
    system_message,
)
from arc_agi_memory_research.tokens import TokenCounter, Usage


@dataclass(frozen=True)
class Decision:
    """An action plus everything needed to account for how it was chosen."""

    action: AgentAction
    parsed: bool
    response_text: str
    context: ContextWindow
    board_tokens: int
    usage: Usage
    overhead: Usage
    reported_usage: Usage | None
    latency_s: float


class MemoryAgent:
    """Chooses one action per observation using a swappable board format and memory."""

    def __init__(
        self,
        llm: LLMClient,
        board_format: BoardFormat,
        memory: Memory,
        counter: TokenCounter,
        seed: int,
    ) -> None:
        self._llm = llm
        self._format = board_format
        self._memory = memory
        self._counter = counter
        self._parser = ActionParser()
        self._fallback_rng = random.Random(seed)
        self._system = system_message(board_format.description)
        self._previous: Observation | None = None
        self._last_action: str | None = None
        self._step = 0

    def reset(self) -> None:
        self._format.reset()
        self._memory.reset()
        self._previous = None
        self._last_action = None
        self._step = 0

    def act(self, obs: Observation) -> Decision:
        board = self._format.render(obs, self._previous)
        current = observation_message(self._step, obs, board, self._last_action)
        context = self._memory.build(self._system, current)
        response = self._llm.complete(context.messages)
        reply = strip_reasoning(response.text)
        action = self._parser.parse(reply, obs.available_actions)
        parsed = action is not None
        action = action or self._fallback(obs)
        self._memory.record(current, assistant_message(reply))
        self._previous, self._last_action = obs, describe_action(action, parsed)
        self._step += 1
        return Decision(
            action=action,
            parsed=parsed,
            response_text=reply,
            context=context,
            board_tokens=self._counter.count_parts(board),
            usage=Usage(context.prompt_tokens, self._counter.count(response.text)),
            overhead=self._format.drain_overhead(),
            reported_usage=response.reported_usage,
            latency_s=response.latency_s,
        )

    def _fallback(self, obs: Observation) -> AgentAction:
        rng = self._fallback_rng
        action = rng.choice(obs.available_actions)
        if action.is_complex():
            return AgentAction(action, rng.randrange(GRID_SIZE), rng.randrange(GRID_SIZE))
        return AgentAction(action)
