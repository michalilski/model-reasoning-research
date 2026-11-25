import numpy as np
import pytest
from arc_agi_memory_research.observation import Observation
from arc_agi_memory_research.tokens import ApproxTokenCounter
from arcengine import GameAction, GameState


def make_observation(grid: np.ndarray, levels: int = 0) -> Observation:
    return Observation(
        grid=grid,
        state=GameState.NOT_FINISHED,
        levels_completed=levels,
        win_levels=3,
        available_actions=(GameAction.ACTION1, GameAction.ACTION6),
        animation_frames=1,
    )


@pytest.fixture
def blank_grid() -> np.ndarray:
    return np.zeros((64, 64), dtype=np.int16)


@pytest.fixture
def counter() -> ApproxTokenCounter:
    return ApproxTokenCounter(image_tokens=100)
