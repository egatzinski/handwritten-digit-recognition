"""From a photo to an ordered table: find the numbers, read them, put them in rows and columns."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from digitsheet.geometry import Box
from digitsheet.recognise import Reading, Recogniser, read_crops
from digitsheet.yolo import YoloModel


@dataclass(frozen=True)
class Cell:
    """A number found on the page, with its place in the table."""

    box: Box
    reading: Reading
    detection_confidence: float
    row: int
    column: int


def read_image(path: str | Path) -> np.ndarray:
    """Load an image as BGR. Raises if the file is missing or not an image."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"image not found: {path}")
    # imdecode instead of imread: imread cannot open non-ASCII paths on Windows.
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"not a readable image: {path}")
    return image


def read_table(image: np.ndarray, detector: YoloModel, recogniser: Recogniser) -> list[Cell]:
    """Find and read every number on a page, in reading order."""
    detections = detector(image)
    boxes = [d.box for d in detections]
    readings = read_crops(image, boxes, recogniser)
    cells = [
        Cell(d.box, reading, d.confidence, row, column)
        for d, reading, (row, column) in zip(detections, readings, arrange(boxes), strict=True)
    ]
    return sorted(cells, key=lambda c: (c.row, c.column))


def arrange(boxes: Sequence[Box]) -> list[tuple[int, int]]:
    """Assign a ``(row, column)`` to every box.

    Rows are chained: a box belongs to the same row as the nearest box to its right that
    overlaps it vertically. Comparing neighbours, not absolute heights, keeps rows intact when
    the page is slightly tilted. The tilt measured along the rows is then removed, and boxes
    whose horizontal extents overlap form a column.
    """
    if not boxes:
        return []
    parent = list(range(len(boxes)))

    def root(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    slopes = []
    for i, a in enumerate(boxes):
        beside = [
            (b.center[0] - a.center[0], j)
            for j, b in enumerate(boxes)
            if b.center[0] > a.x2
            and min(a.y2, b.y2) - max(a.y1, b.y1) > 0.5 * min(a.height, b.height)
        ]
        if beside:
            distance, j = min(beside)
            slopes.append((boxes[j].center[1] - a.center[1]) / distance)
            parent[root(i)] = root(j)
    slope = float(np.median(slopes)) if slopes else 0.0

    lines: dict[int, list[float]] = {}
    for i, b in enumerate(boxes):
        lines.setdefault(root(i), []).append(b.center[1] - slope * b.center[0])
    typical_height = float(np.median([b.height for b in boxes]))
    row_of: dict[int, int] = {}
    row, previous = -1, -np.inf
    for key in sorted(lines, key=lambda k: float(np.mean(lines[k]))):
        height = float(np.mean(lines[key]))
        if height - previous > 0.5 * typical_height:  # otherwise a chain broken in two: same row
            row += 1
        row_of[key], previous = row, height
    # Trim the ends so that a long number just touching the next column does not merge the two.
    trim = 0.15 * typical_height
    columns = _merge_intervals(
        [(b.x1 + slope * b.center[1] + trim, b.x2 + slope * b.center[1] - trim) for b in boxes]
    )
    return [(row_of[root(i)], columns[i]) for i in range(len(boxes))]


def _merge_intervals(intervals: Sequence[tuple[float, float]]) -> list[int]:
    """Number groups of overlapping intervals from left to right."""
    group = [0] * len(intervals)
    current, end = -1, -np.inf
    for i in sorted(range(len(intervals)), key=lambda i: intervals[i]):
        start, stop = intervals[i]
        if start > end:
            current += 1
        end = max(end, stop)
        group[i] = current
    return group


def to_frame(cells: Sequence[Cell], with_confidence: bool = True) -> pd.DataFrame:
    """Lay the cells out as a table of strings such as ``45 (0.64)``.

    Unreadable numbers appear as ``?`` so they are not mistaken for blank cells.
    """
    if not cells:
        return pd.DataFrame()
    n_rows = max(c.row for c in cells) + 1
    n_columns = max(c.column for c in cells) + 1
    table = [[""] * n_columns for _ in range(n_rows)]
    for c in cells:
        value = c.reading.text or "?"
        if with_confidence:
            value += f" ({c.reading.confidence:.2f})"
        # Two boxes can share a cell if a number was detected in two pieces.
        table[c.row][c.column] = f"{table[c.row][c.column]} {value}".strip()
    return pd.DataFrame(table)


def annotate(image: np.ndarray, cells: Sequence[Cell]) -> np.ndarray:
    """Draw each detected number and what was read."""
    out = image.copy()
    for c in cells:
        x1, y1, x2, y2 = (round(v) for v in c.box)
        cv2.rectangle(out, (x1, y1), (x2, y2), (40, 40, 220), 1, cv2.LINE_AA)
        text = c.reading.text or "?"
        place = (x1, max(y1 - 3, 10))
        cv2.putText(out, text, place, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 220), 1, cv2.LINE_AA)
    return out
