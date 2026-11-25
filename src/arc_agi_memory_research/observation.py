"""Agent-facing view of a single game frame."""

from dataclasses import dataclass

import numpy as np
from arcengine import FrameDataRaw, GameAction, GameState


@dataclass(frozen=True)
class Observation:
    """Last rendered frame of a step plus game progress."""

    grid: np.ndarray
    state: GameState
    levels_completed: int
    win_levels: int
    available_actions: tuple[GameAction, ...]
    animation_frames: int

    @classmethod
    def from_frame_data(cls, data: FrameDataRaw) -> "Observation":
        return cls(
            grid=np.asarray(data.frame[-1], dtype=np.int16),
            state=data.state,
            levels_completed=data.levels_completed,
            win_levels=data.win_levels,
            available_actions=tuple(GameAction.from_id(a) for a in data.available_actions),
            animation_frames=len(data.frame),
        )

    @property
    def is_over(self) -> bool:
        return self.state in (GameState.WIN, GameState.GAME_OVER)

    def hex_rows(self) -> list[str]:
        return ["".join(f"{v:x}" for v in row) for row in self.grid]
