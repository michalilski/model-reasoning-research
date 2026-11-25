"""State encoding written by the agent itself as Python code."""

from arc_agi_memory_research.formats.base import BoardFormat, ContentParts, text_part
from arc_agi_memory_research.formats.grid import grid_text
from arc_agi_memory_research.formats.objects import ObjectListFormat
from arc_agi_memory_research.formats.sandbox import EncoderError, EncoderSandbox, extract_code
from arc_agi_memory_research.llm import LLMClient
from arc_agi_memory_research.observation import Observation
from arc_agi_memory_research.prompts import encoder_messages
from arc_agi_memory_research.tokens import TokenCounter, Usage


class AgentEncodedFormat(BoardFormat):
    """The model writes `encode(grid)` once per level; its output replaces the raw board."""

    name = "agent_encoded"
    description = (
        "a compact state description produced by an encoder you wrote for this level; "
        "if the encoder fails, an object list is shown instead."
    )

    def __init__(self, llm: LLMClient, counter: TokenCounter, sandbox: EncoderSandbox) -> None:
        self._llm = llm
        self._counter = counter
        self._sandbox = sandbox
        self._fallback = ObjectListFormat()
        self._code: str | None = None
        self._level: int | None = None
        self._overhead = Usage()
        self.encoder_failures = 0

    def reset(self) -> None:
        self._code = None
        self._level = None
        self._overhead = Usage()
        self.encoder_failures = 0

    def drain_overhead(self) -> Usage:
        overhead, self._overhead = self._overhead, Usage()
        return overhead

    def render(self, obs: Observation, previous: Observation | None) -> ContentParts:
        if self._level != obs.levels_completed:
            self._level = obs.levels_completed
            self._code = self._write_encoder(obs)
        if self._code is not None:
            try:
                encoded = self._sandbox.run(self._code, obs.grid.tolist())
                return [text_part("Encoded state:\n" + encoded)]
            except EncoderError:
                self.encoder_failures += 1
                self._code = None
        return [text_part("Encoder unavailable. " + self._fallback.describe(obs.grid))]

    def _write_encoder(self, obs: Observation) -> str | None:
        messages = encoder_messages(grid_text(obs))
        response = self._llm.complete(messages)
        self._overhead += Usage(
            self._counter.count_messages(messages), self._counter.count(response.text)
        )
        return extract_code(response.text)
