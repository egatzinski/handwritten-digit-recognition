"""Boxes and the few operations the pipeline needs on them."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np


class Box(NamedTuple):
    """Axis-aligned box in pixels."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        """Horizontal extent."""
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        """Vertical extent."""
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[float, float]:
        """Centre point ``(x, y)``."""
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2

    def pad(self, amount: float) -> Box:
        """Grow the box by ``amount`` pixels on every side."""
        return Box(self.x1 - amount, self.y1 - amount, self.x2 + amount, self.y2 + amount)


def crop(image: np.ndarray, box: Box) -> np.ndarray:
    """Cut ``box`` out of ``image``, clipped to the image and never empty."""
    h, w = image.shape[:2]
    x1 = min(max(int(np.floor(box.x1)), 0), w - 1)
    y1 = min(max(int(np.floor(box.y1)), 0), h - 1)
    x2 = min(max(int(np.ceil(box.x2)), x1 + 1), w)
    y2 = min(max(int(np.ceil(box.y2)), y1 + 1), h)
    return image[y1:y2, x1:x2]


def iou(a: Box, b: Box) -> float:
    """Intersection over union."""
    inter_w = min(a.x2, b.x2) - max(a.x1, b.x1)
    inter_h = min(a.y2, b.y2) - max(a.y1, b.y1)
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    inter = inter_w * inter_h
    return inter / (a.width * a.height + b.width * b.height - inter)


def match_boxes(
    predicted: Sequence[Box], actual: Sequence[Box], min_iou: float = 0.5
) -> dict[int, int]:
    """Pair boxes one to one, best overlap first. Returns ``{actual index: predicted index}``."""
    pairs = sorted(
        ((iou(p, a), i, j) for i, p in enumerate(predicted) for j, a in enumerate(actual)),
        reverse=True,
    )
    matches: dict[int, int] = {}
    used: set[int] = set()
    for overlap, i, j in pairs:
        if overlap < min_iou:
            break
        if i not in used and j not in matches:
            matches[j] = i
            used.add(i)
    return matches
