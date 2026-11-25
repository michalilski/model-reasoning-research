"""Connected-component object list format."""

import numpy as np
from scipy import ndimage

from arc_agi_memory_research.formats.base import BoardFormat, ContentParts, text_part
from arc_agi_memory_research.observation import Observation


class ObjectListFormat(BoardFormat):
    """Same-color connected regions with bounding box and size."""

    name = "objects"
    description = (
        "the background color and a list of same-color connected objects: "
        "color, bounding box x0-x1 y0-y1 (inclusive), and cell count."
    )

    def __init__(self, max_objects: int = 120) -> None:
        self._max_objects = max_objects

    def render(self, obs: Observation, previous: Observation | None) -> ContentParts:
        return [text_part(self.describe(obs.grid))]

    def describe(self, grid: np.ndarray) -> str:
        background = int(np.bincount(grid.ravel()).argmax())
        objects = self._objects(grid, background)
        lines = [f"Background color {background:x}. {len(objects)} objects:"]
        lines += objects[: self._max_objects]
        if len(objects) > self._max_objects:
            lines.append(f"... {len(objects) - self._max_objects} smaller objects omitted")
        return "\n".join(lines)

    @staticmethod
    def _objects(grid: np.ndarray, background: int) -> list[str]:
        found: list[tuple[int, str]] = []
        for color in np.unique(grid):
            if color == background:
                continue
            labels, _ = ndimage.label(grid == color)
            for index, region in enumerate(ndimage.find_objects(labels), start=1):
                size = int((labels[region] == index).sum())
                y, x = region
                found.append(
                    (
                        size,
                        f"color {color:x}: x {x.start}-{x.stop - 1} y {y.start}-{y.stop - 1}, "
                        f"{size} cells",
                    )
                )
        return [text for _, text in sorted(found, key=lambda item: -item[0])]
