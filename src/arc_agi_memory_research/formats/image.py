"""Rendered PNG image format for multimodal models."""

import base64
import io

import numpy as np
from arc_agi.rendering import COLOR_MAP, hex_to_rgb
from PIL import Image

from arc_agi_memory_research.formats.base import BoardFormat, ContentParts, text_part
from arc_agi_memory_research.observation import Observation

PALETTE = np.array([hex_to_rgb(COLOR_MAP[i]) for i in range(16)], dtype=np.uint8)


class ImageFormat(BoardFormat):
    """The board as an upscaled PNG in the official ARC palette."""

    name = "image"
    description = "an image of the board; each grid cell is a square block of pixels."

    def __init__(self, scale: int = 8) -> None:
        self._scale = scale

    def render(self, obs: Observation, previous: Observation | None) -> ContentParts:
        return [text_part("Board image:"), self.image_part(obs.grid)]

    def image_part(self, grid: np.ndarray) -> dict[str, object]:
        pixels = PALETTE[grid].repeat(self._scale, axis=0).repeat(self._scale, axis=1)
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode()
        return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}
