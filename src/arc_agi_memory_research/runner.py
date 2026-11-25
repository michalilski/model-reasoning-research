"""Runs one episode and writes a lossless step log plus a result summary."""

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from arc_agi import Arcade
from arcengine import GameAction, GameState

from arc_agi_memory_research.actions import AgentAction
from arc_agi_memory_research.agent import Decision, MemoryAgent
from arc_agi_memory_research.environment import GameEnvironment
from arc_agi_memory_research.observation import Observation
from arc_agi_memory_research.tokens import Usage


@dataclass(frozen=True)
class EpisodeSpec:
    """What to play and under which condition."""

    condition: str
    game_id: str
    seed: int
    max_actions: int

    @property
    def key(self) -> str:
        return f"{self.condition}__{self.game_id}__s{self.seed}"


@dataclass
class EpisodeResult:
    """Outcome and cost of one episode."""

    condition: str
    game_id: str
    seed: int
    score: float
    levels_completed: int
    win_levels: int
    actions: int
    resets: int
    final_state: str
    prompt_tokens: int
    completion_tokens: int
    overhead_tokens: int
    reported_prompt_tokens: int | None
    reported_completion_tokens: int | None
    board_tokens_mean: float
    past_turns_mean: float
    unparsed_actions: int
    over_budget_steps: int
    llm_seconds: float
    wall_seconds: float
    baseline_actions: list[int] = field(default_factory=list)
    level_actions: list[int] = field(default_factory=list)
    level_scores: list[float] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens + self.overhead_tokens

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> "EpisodeResult":
        return cls(**json.loads(path.read_text()))


class StepLog:
    """Append-only JSONL log with the raw board and model reply of every step."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("w")

    def write(self, step: int, obs: Observation, decision: Decision | None, event: str) -> None:
        record = {
            "step": step,
            "event": event,
            "state": obs.state.value,
            "levels_completed": obs.levels_completed,
            "board": obs.hex_rows(),
        }
        if decision is not None:
            record |= {
                "action": str(decision.action),
                "parsed": decision.parsed,
                "reply": decision.response_text,
                "prompt_tokens": decision.usage.prompt_tokens,
                "board_tokens": decision.board_tokens,
                "past_turns": decision.context.past_turns,
            }
        self._file.write(json.dumps(record) + "\n")

    def close(self) -> None:
        self._file.close()


class CostTracker:
    """Accumulates per-step decision costs."""

    def __init__(self) -> None:
        self.usage = Usage()
        self.overhead = Usage()
        self.reported: Usage | None = Usage()
        self.board_tokens: list[int] = []
        self.past_turns: list[int] = []
        self.unparsed = 0
        self.over_budget = 0
        self.llm_seconds = 0.0

    def add(self, decision: Decision) -> None:
        self.usage += decision.usage
        self.overhead += decision.overhead
        if self.reported is not None and decision.reported_usage is not None:
            self.reported += decision.reported_usage
        else:
            self.reported = None
        self.board_tokens.append(decision.board_tokens)
        self.past_turns.append(decision.context.past_turns)
        self.unparsed += not decision.parsed
        self.over_budget += decision.context.over_budget
        self.llm_seconds += decision.latency_s


def mean(values: list[int]) -> float:
    return sum(values) / len(values) if values else 0.0


class EpisodeRunner:
    """Plays one game with one agent until win or the action limit."""

    def __init__(self, arcade: Arcade, log_dir: Path) -> None:
        self._arcade = arcade
        self._log_dir = log_dir

    def run(self, spec: EpisodeSpec, agent: MemoryAgent) -> EpisodeResult:
        start = time.perf_counter()
        env = GameEnvironment(self._arcade, spec.game_id, spec.seed)
        log = StepLog(self._log_dir / f"{spec.key}.jsonl")
        costs = CostTracker()
        agent.reset()
        obs = env.reset()
        log.write(0, obs, None, "start")
        resets = 0
        for step in range(1, spec.max_actions + 1):
            if obs.state is GameState.WIN:
                break
            if obs.state is GameState.GAME_OVER:
                obs = env.step(AgentAction(GameAction.RESET))
                resets += 1
                log.write(step, obs, None, "auto_reset")
            decision = agent.act(obs)
            costs.add(decision)
            obs = env.step(decision.action)
            log.write(step, obs, decision, "action")
        log.close()
        return self._result(spec, env, obs, costs, resets, time.perf_counter() - start)

    @staticmethod
    def _result(
        spec: EpisodeSpec,
        env: GameEnvironment,
        obs: Observation,
        costs: CostTracker,
        resets: int,
        wall_seconds: float,
    ) -> EpisodeResult:
        score = env.score()
        return EpisodeResult(
            condition=spec.condition,
            game_id=spec.game_id,
            seed=spec.seed,
            score=score.score,
            levels_completed=obs.levels_completed,
            win_levels=obs.win_levels,
            actions=score.actions,
            resets=resets,
            final_state=obs.state.value,
            prompt_tokens=costs.usage.prompt_tokens,
            completion_tokens=costs.usage.completion_tokens,
            overhead_tokens=costs.overhead.total,
            reported_prompt_tokens=costs.reported.prompt_tokens if costs.reported else None,
            reported_completion_tokens=costs.reported.completion_tokens if costs.reported else None,
            board_tokens_mean=mean(costs.board_tokens),
            past_turns_mean=mean(costs.past_turns),
            unparsed_actions=costs.unparsed,
            over_budget_steps=costs.over_budget,
            llm_seconds=costs.llm_seconds,
            wall_seconds=wall_seconds,
            baseline_actions=env.baseline_actions,
            level_actions=list(score.level_actions or []),
            level_scores=list(score.level_scores or []),
        )
