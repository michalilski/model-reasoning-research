"""ARC-AGI-3 game access through the official toolkit."""

import logging

from arc_agi import Arcade, EnvironmentScore, OperationMode

from arc_agi_memory_research.actions import AgentAction
from arc_agi_memory_research.observation import Observation


def create_arcade(mode: str, environments_dir: str, log_level: int = logging.WARNING) -> Arcade:
    """Build a shared Arcade; `normal` downloads missing games, `offline` uses local ones."""
    logger = logging.getLogger("arc_agi")
    logger.setLevel(log_level)
    return Arcade(
        operation_mode=OperationMode(mode),
        environments_dir=environments_dir,
        logger=logger,
    )


class GameEnvironment:
    """One play-through of one game, scored on its own local scorecard."""

    def __init__(self, arcade: Arcade, game_id: str, seed: int) -> None:
        self._arcade = arcade
        self._game_id = game_id
        self._scorecard_id = arcade.create_scorecard(tags=[game_id, f"seed-{seed}"])
        env = arcade.make(game_id, seed=seed, scorecard_id=self._scorecard_id)
        if env is None:
            raise RuntimeError(f"Could not create environment for game '{game_id}'")
        self._env = env

    @property
    def baseline_actions(self) -> list[int]:
        return list(self._env.info.baseline_actions or [])

    def reset(self) -> Observation:
        return self._observe(self._env.reset())

    def step(self, action: AgentAction) -> Observation:
        return self._observe(self._env.step(action.action, data=action.data()))

    def score(self) -> EnvironmentScore:
        card = self._arcade.get_scorecard(self._scorecard_id)
        entry = card.find_environment(self._game_id) if card else None
        if entry is None or not entry.runs:
            raise RuntimeError(f"No scorecard entry for game '{self._game_id}'")
        return entry.runs[-1]

    @staticmethod
    def _observe(frame_data: object) -> Observation:
        if frame_data is None:
            raise RuntimeError("Environment returned no frame data")
        return Observation.from_frame_data(frame_data)
