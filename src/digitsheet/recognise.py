"""Three ways to read a cropped number: Tesseract, an MNIST-trained CNN, and YOLO.

Each recogniser takes a BGR crop containing one number and returns a :class:`Reading`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import onnxruntime as ort

from digitsheet.data import CLASSES
from digitsheet.geometry import Box, crop
from digitsheet.yolo import YoloModel


@dataclass(frozen=True)
class Reading:
    """A recognised number and the mean confidence of its characters (0 if nothing was read)."""

    text: str
    confidence: float


class Recogniser(Protocol):
    """Anything that can read a cropped number."""

    def __call__(self, image: np.ndarray) -> Reading:
        """Read a BGR crop."""
        ...


class YoloRecogniser:
    """The dissertation's approach: detect every character, then read them left to right."""

    def __init__(self, path: str | Path, min_confidence: float = 0.5) -> None:
        self.model = YoloModel(path, min_confidence)

    def __call__(self, image: np.ndarray) -> Reading:
        """Read a BGR crop."""
        found = sorted(self.model(image), key=lambda d: d.box.center[0])
        if not found:
            return Reading("", 0.0)
        text = "".join(CLASSES[d.class_id] for d in found)
        return Reading(text, float(np.mean([d.confidence for d in found])))


class CnnRecogniser:
    """The dissertation's baseline: cut the number into symbols, classify each with a CNN.

    The CNN only knows single, cleanly separated digits. Touching digits end up in one segment
    and are misread, which is the weakness the YOLO recogniser addresses.
    """

    def __init__(self, path: str | Path) -> None:
        if not Path(path).is_file():
            raise FileNotFoundError(f"model not found: {path}")
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, image: np.ndarray) -> Reading:
        """Read a BGR crop."""
        symbols = segment(image)
        if not symbols:
            return Reading("", 0.0)
        digits = [s for s in symbols if s is not None]
        probabilities = iter(self.classify(np.stack(digits)) if digits else [])
        text, confidence = "", []
        for symbol in symbols:
            if symbol is None:
                text += "."
                continue
            p = next(probabilities)
            text += str(int(p.argmax()))
            confidence.append(float(p.max()))
        return Reading(text, float(np.mean(confidence)) if confidence else 0.0)

    def classify(self, digits: np.ndarray) -> np.ndarray:
        """Class probabilities for ``(n, 28, 28)`` MNIST-style images (uint8)."""
        batch = digits[:, None].astype(np.float32) / 255
        logits = self.session.run(None, {self.input_name: batch})[0]
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)


def segment(image: np.ndarray) -> list[np.ndarray | None]:
    """Split a number into 28x28 MNIST-style digits, left to right. ``None`` is a decimal point."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = 64 / gray.shape[0]
    size = (max(1, round(gray.shape[1] * scale)), 64)
    gray = cv2.GaussianBlur(cv2.resize(gray, size, interpolation=cv2.INTER_CUBIC), (0, 0), 1)
    ink = 255 - gray
    threshold, mask = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    parts = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        is_line = min(w, h) <= 5 and max(w, h) >= 58
        if area >= 12 and not is_line:
            parts.append((i, x, y, w, h))
    if not parts:
        return []
    tallest = max(h for *_, h in parts)
    background = float(np.median(ink[mask == 0])) if (mask == 0).any() else 0.0
    symbols: list[tuple[int, np.ndarray | None]] = []
    for i, x, y, w, h in parts:
        if h >= 0.45 * tallest:
            cut = np.where(labels == i, ink.astype(np.float32) - background, 0)
            cut = np.clip(cut * 255 / max(threshold * 1.6 - background, 1), 0, 255)
            symbols.append((x + w // 2, mnist_style(cut[y : y + h, x : x + w].astype(np.uint8))))
        elif h <= 0.3 * tallest and w <= 0.3 * tallest and y + h / 2 > 40:
            symbols.append((x + w // 2, None))
    return [s for _, s in sorted(symbols, key=lambda item: item[0])]


def mnist_style(digit: np.ndarray) -> np.ndarray:
    """Scale a digit into a 20x20 box and centre its mass in 28x28, as MNIST was prepared."""
    h, w = digit.shape
    scale = 20 / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    small = cv2.resize(digit, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    out = np.zeros((28, 28), np.uint8)
    top, left = (28 - size[1]) // 2, (28 - size[0]) // 2
    out[top : top + size[1], left : left + size[0]] = small
    m = cv2.moments(out)
    if m["m00"] == 0:
        return out
    shift = np.float32([[1, 0, 13.5 - m["m10"] / m["m00"]], [0, 1, 13.5 - m["m01"] / m["m00"]]])
    return cv2.warpAffine(out, shift, (28, 28))


class Tesseract:
    """Baseline: the Tesseract command-line OCR engine, restricted to digits and points.

    The page modes and the crop height were the best of several tried on validation sheets, so
    that the comparison does not rest on poor settings.
    """

    PAGE_MODE = 11  # sparse text: find as much text as possible, in no particular order
    LINE_MODE = 7  # a single line of text
    LINE_HEIGHT = 40

    def __init__(self, command: str = "tesseract") -> None:
        found = shutil.which(command)
        if found is None:
            raise FileNotFoundError(
                f"{command!r} not found; install Tesseract from https://tesseract-ocr.github.io"
            )
        self.command = found

    def __call__(self, image: np.ndarray) -> Reading:
        """Read a BGR crop as a single line of text."""
        scale = self.LINE_HEIGHT / image.shape[0]
        big = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        big = cv2.copyMakeBorder(big, 16, 16, 16, 16, cv2.BORDER_REPLICATE)
        words = self._run(big, self.LINE_MODE)
        if not words:
            return Reading("", 0.0)
        text = "".join(t for t, _, _ in words)
        return Reading(text, float(np.mean([c for _, c, _ in words])))

    def read_page(self, image: np.ndarray) -> list[tuple[Reading, Box]]:
        """Read a whole page with Tesseract's own layout analysis."""
        return [(Reading(t, c), b) for t, c, b in self._run(image, self.PAGE_MODE)]

    def _run(self, image: np.ndarray, page_mode: int) -> list[tuple[str, float, Box]]:
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("could not encode the image")
        options = ["--psm", str(page_mode), "--dpi", "150", "-c"]
        result = subprocess.run(
            [
                self.command,
                "stdin",
                "stdout",
                *options,
                f"tessedit_char_whitelist={CLASSES}",
                "tsv",
            ],
            input=png.tobytes(),
            capture_output=True,
            env={**os.environ, "OMP_THREAD_LIMIT": "1"},  # sheets already run in parallel
            check=True,
        )
        return parse_tesseract_tsv(result.stdout.decode("utf-8"))


def parse_tesseract_tsv(tsv: str) -> list[tuple[str, float, Box]]:
    """Extract ``(text, confidence, box)`` of every word from Tesseract's TSV output."""
    words = []
    for line in tsv.splitlines()[1:]:
        fields = line.split("\t")
        if len(fields) < 12 or not fields[11].strip():
            continue
        x, y, w, h = (int(v) for v in fields[6:10])
        words.append((fields[11].strip(), float(fields[10]) / 100, Box(x, y, x + w, y + h)))
    return words


CROP_PADDING = 4
"""Pixels added around a detected number before reading it."""


def read_crops(image: np.ndarray, boxes: list[Box], recogniser: Recogniser) -> list[Reading]:
    """Read the number inside each box."""
    return [recogniser(crop(image, box.pad(CROP_PADDING))) for box in boxes]
