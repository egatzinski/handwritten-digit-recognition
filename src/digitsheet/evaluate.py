"""Score detection, recognition and the finished table against the known truth."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from digitsheet.data import Sheet
from digitsheet.geometry import Box, match_boxes
from digitsheet.pipeline import Cell, arrange
from digitsheet.recognise import Reading, Recogniser, Tesseract, read_crops
from digitsheet.yolo import YoloModel


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance: the fewest single-character edits turning ``a`` into ``b``."""
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


@dataclass(frozen=True)
class SheetScore:
    """Counts for one sheet. Totals are pooled over sheets, so large sheets weigh more."""

    numbers: int  # numbers written on the sheet
    detected: int  # of those, found with IoU >= 0.5
    predicted: int  # boxes the method reported
    exact: int  # numbers read exactly right
    characters: int
    character_errors: int
    placed: int  # read exactly right and in the right row and column


def score_sheet(sheet: Sheet, cells: Sequence[Cell]) -> SheetScore:
    """Compare the cells found on a sheet with what was written.

    A number that was not detected counts as read wrong, with every character missed.
    """
    matches = match_boxes([c.box for c in cells], [e.box for e in sheet.entries])
    exact = placed = errors = 0
    for i, entry in enumerate(sheet.entries):
        cell = cells[matches[i]] if i in matches else None
        read = cell.reading.text if cell else ""
        errors += edit_distance(read, entry.text)
        if cell and read == entry.text:
            exact += 1
            placed += (cell.row, cell.column) == (entry.row, entry.column)
    return SheetScore(
        numbers=len(sheet.entries),
        detected=len(matches),
        predicted=len(cells),
        exact=exact,
        characters=sum(len(e.text) for e in sheet.entries),
        character_errors=errors,
        placed=placed,
    )


def pooled(scores: pd.DataFrame) -> pd.Series:
    """Turn summed counts into rates."""
    t = scores.sum()
    return pd.Series(
        {
            "detection_recall": t["detected"] / t["numbers"],
            "detection_precision": t["detected"] / max(t["predicted"], 1),
            "numbers_exact": t["exact"] / t["numbers"],
            "character_error_rate": t["character_errors"] / t["characters"],
            "right_cell": t["placed"] / t["numbers"],
        }
    )


def summarise(scores: Sequence[SheetScore], n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """Pooled rates, with a 95% bootstrap interval for ``numbers_exact``.

    Whole sheets are resampled, because numbers on one sheet share its pen, light and blur.
    """
    frame = pd.DataFrame([vars(s) for s in scores]).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(frame), (n_boot, len(frame)))
    exact, numbers = frame["exact"].to_numpy(), frame["numbers"].to_numpy()
    rates = exact[draws].sum(axis=1) / numbers[draws].sum(axis=1)
    low, high = np.percentile(rates, [2.5, 97.5])
    return {
        "sheets": len(frame),
        "numbers": int(numbers.sum()),
        **pooled(frame).to_dict(),
        "numbers_exact_low": float(low),
        "numbers_exact_high": float(high),
    }


def _cells(boxes: list[Box], readings: list[Reading], confidences: list[float]) -> list[Cell]:
    return [
        Cell(b, r, c, row, column)
        for b, r, c, (row, column) in zip(boxes, readings, confidences, arrange(boxes), strict=True)
    ]


def _evaluate_sheet(
    sheet: Sheet, detector: YoloModel, recognisers: dict[str, Recogniser]
) -> dict[tuple[str, str], SheetScore]:
    """Score every recogniser on one sheet, keyed by ``(setting, recogniser)``."""
    found = detector(sheet.image)
    boxes = [d.box for d in found]
    confidences = [d.confidence for d in found]
    truth = [e.box for e in sheet.entries]
    scores = {}
    for name, recogniser in recognisers.items():
        if isinstance(recogniser, Tesseract):
            words = recogniser.read_page(sheet.image)
            page = _cells([b for _, b in words], [r for r, _ in words], [1.0] * len(words))
            scores["full page", name] = score_sheet(sheet, page)
        read = _cells(boxes, read_crops(sheet.image, boxes, recogniser), confidences)
        scores["pipeline", name] = score_sheet(sheet, read)
        ideal = _cells(truth, read_crops(sheet.image, truth, recogniser), [1.0] * len(truth))
        scores["true boxes", name] = score_sheet(sheet, ideal)
    return scores


def evaluate(
    sheets: Sequence[Sheet],
    detector: YoloModel,
    recognisers: dict[str, Recogniser],
    progress: Callable[[str], None] = lambda message: None,
    workers: int = 1,
) -> pd.DataFrame:
    """Compare recognisers on the same sheets, one row per experiment.

    Three settings separate the sources of error:

    * ``full page``: Tesseract alone, with its own layout analysis (no detector).
    * ``pipeline``: numbers are found by the YOLO detector, then read.
    * ``true boxes``: numbers are cut out at their known position, so only reading is tested.
    """
    scores: dict[tuple[str, str], list[SheetScore]] = {}
    with ThreadPoolExecutor(workers) as pool:
        results = pool.map(lambda sheet: _evaluate_sheet(sheet, detector, recognisers), sheets)
        for n, result in enumerate(results, start=1):
            for key, score in result.items():
                scores.setdefault(key, []).append(score)
            progress(f"sheet {n}/{len(sheets)}")
    rows = [
        {"setting": setting, "recogniser": name, **summarise(s)}
        for (setting, name), s in scores.items()
    ]
    return pd.DataFrame(rows).sort_values(["setting", "recogniser"], ignore_index=True)
