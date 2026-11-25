"""Full-grid and frame-diff text formats."""

import numpy as np

from arc_agi_memory_research.formats.base import BoardFormat, ContentParts, text_part
from arc_agi_memory_research.observation import Observation


def grid_text(obs: Observation) -> str:
    return "\n".join(obs.hex_rows())


class FullGridFormat(BoardFormat):
    """Every cell as one hex digit, one line per row."""

    name = "full_grid"
    description = "64 lines of 64 hex digits (0-f); line y, character x is the cell color."

    def render(self, obs: Observation, previous: Observation | None) -> ContentParts:
        return [text_part("Board:\n" + grid_text(obs))]


class DiffFormat(BoardFormat):
    """Changed cells since the previous frame; a full grid on the first frame or big changes."""

    name = "diff"
    description = (
        "the first board and boards after large changes are 64 lines of 64 hex digits; "
        "otherwise only changed cells are listed as `old->new: (x,y) ...`."
    )

    def __init__(self, max_changed_cells: int = 256) -> None:
        self._max_changed_cells = max_changed_cells

    def render(self, obs: Observation, previous: Observation | None) -> ContentParts:
        if previous is None:
            return [text_part("Full board:\n" + grid_text(obs))]
        ys, xs = np.nonzero(obs.grid != previous.grid)
        if len(xs) == 0:
            return [text_part("Board unchanged.")]
        if len(xs) > self._max_changed_cells:
            return [text_part(f"{len(xs)} cells changed. Full board:\n" + grid_text(obs))]
        return [text_part(f"{len(xs)} cells changed:\n" + self._describe(obs, previous, xs, ys))]

    @staticmethod
    def _describe(obs: Observation, previous: Observation, xs: np.ndarray, ys: np.ndarray) -> str:
        groups: dict[tuple[int, int], list[str]] = {}
        for x, y in zip(xs.tolist(), ys.tolist()):
            key = (int(previous.grid[y, x]), int(obs.grid[y, x]))
            groups.setdefault(key, []).append(f"({x},{y})")
        return "\n".join(f"{a:x}->{b:x}: {' '.join(cells)}" for (a, b), cells in groups.items())
