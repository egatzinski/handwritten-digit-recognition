"""MNIST download and the synthetic sheet generator.

The dissertation used laboratory notebook pages that cannot be published. The sheets here are
generated instead: MNIST digits are written into a table on an artificial page, which is then
tilted, blurred, unevenly lit and made noisy. Every box and value is known exactly.

Training sheets only use digits from the MNIST training set and test sheets only use digits
from the MNIST test set, so no handwritten digit is shared between them.
"""

from __future__ import annotations

import gzip
import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from digitsheet.geometry import Box

CLASSES = "0123456789."
"""Characters the recogniser knows, in class-index order."""

MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST_FILES = {
    "train_images": ("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873"),
    "train_labels": ("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432"),
    "test_images": ("t10k-images-idx3-ubyte.gz", "9fb629c4189551a2d022fa330f9573f3"),
    "test_labels": ("t10k-labels-idx1-ubyte.gz", "ec29112dd5afa0611ce80d1b7f02629c"),
}
VALIDATION_DIGITS = 10_000
"""The last MNIST training images, held out for validation."""


@dataclass(frozen=True)
class Digits:
    """Handwritten digits: 28x28 images (white ink on black) and their labels."""

    images: np.ndarray
    labels: np.ndarray

    def __post_init__(self) -> None:
        if len(self.images) != len(self.labels):
            raise ValueError("images and labels must have the same length")


def parse_idx(raw: bytes) -> np.ndarray:
    """Parse an unsigned-byte IDX file (the MNIST format)."""
    if raw[:3] != b"\x00\x00\x08":
        raise ValueError("not an unsigned-byte IDX file")
    n_dims = raw[3]
    shape = np.frombuffer(raw, dtype=">i4", count=n_dims, offset=4)
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * n_dims).reshape(shape)


def fetch(url: str, path: Path, checksum: str, algorithm: str = "sha256") -> Path:
    """Download ``url`` to ``path`` unless it is there already, and verify its checksum."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as response:  # fixed https URLs only
            body = response.read()
        partial = path.with_suffix(path.suffix + ".part")
        partial.write_bytes(body)
        partial.replace(path)
    if hashlib.new(algorithm, path.read_bytes(), usedforsecurity=False).hexdigest() != checksum:
        raise ValueError(f"checksum mismatch for {path}; delete it and try again")
    return path


def load_mnist(split: str, cache_dir: str | Path = "data/mnist") -> Digits:
    """Load the ``train``, ``val`` or ``test`` digits, downloading MNIST (11 MB) if needed."""
    if split not in ("train", "val", "test"):
        raise ValueError("split must be 'train', 'val' or 'test'")
    source = "test" if split == "test" else "train"
    arrays = []
    for kind in ("images", "labels"):
        name, md5 = MNIST_FILES[f"{source}_{kind}"]
        path = fetch(MNIST_URL + name, Path(cache_dir) / name, md5, "md5")
        arrays.append(parse_idx(gzip.decompress(path.read_bytes())))
    images, labels = arrays
    if split == "train":
        images, labels = images[:-VALIDATION_DIGITS], labels[:-VALIDATION_DIGITS]
    elif split == "val":
        images, labels = images[-VALIDATION_DIGITS:], labels[-VALIDATION_DIGITS:]
    return Digits(images, labels)


@dataclass(frozen=True)
class Entry:
    """One handwritten number on a sheet."""

    text: str
    box: Box
    row: int
    column: int
    symbols: tuple[tuple[str, Box], ...]


@dataclass(frozen=True)
class Sheet:
    """A generated page (BGR image) and everything written on it."""

    image: np.ndarray
    entries: tuple[Entry, ...]

    def table(self) -> list[list[str]]:
        """The written values as rows of cells. Blank cells are empty strings."""
        rows = max(e.row for e in self.entries) + 1
        columns = max(e.column for e in self.entries) + 1
        cells = [[""] * columns for _ in range(rows)]
        for e in self.entries:
            cells[e.row][e.column] = e.text
        return cells


def make_sheet(digits: Digits, rng: np.random.Generator) -> Sheet:
    """Generate one page with a random layout, pen, paper and camera."""
    n_rows, n_columns = int(rng.integers(6, 15)), int(rng.integers(2, 6))
    row_h = int(rng.integers(44, 62))
    col_w = round(row_h * rng.uniform(3.6, 4.4))
    margin = int(rng.integers(30, 70))
    height, width = 2 * margin + n_rows * row_h, 2 * margin + n_columns * col_w

    ink = np.zeros((height, width), np.float32)  # 0 = paper, 1 = full ink
    by_label = [np.flatnonzero(digits.labels == d) for d in range(10)]
    # People write a column roughly aligned: left, centred or right (0, 0.5 or 1).
    alignment = rng.choice([0.0, 0.5, 1.0], n_columns)
    written = []
    for row in range(n_rows):
        for column in range(n_columns):
            if rng.random() < 0.05:
                continue  # blank cell
            text = _random_number(rng)
            left, top = margin + column * col_w, margin + row * row_h
            where = float(np.clip(alignment[column] + rng.normal(0, 0.08), 0, 1))
            symbols = _write(ink, text, (left, top, col_w, row_h), where, digits, by_label, rng)
            written.append((text, row, column, symbols))
    if not written:
        return make_sheet(digits, rng)

    page = _paper(height, width, rng)
    if rng.random() < 0.7:
        _rule(page, margin, n_rows, n_columns, row_h, col_w, rng)
    pen = np.array(
        [rng.uniform(60, 150), rng.uniform(20, 60), rng.uniform(10, 50)]
        if rng.random() < 0.6
        else [rng.uniform(20, 70)] * 3,
        np.float32,
    )
    alpha = (ink * rng.uniform(0.75, 1.0))[..., None]
    page = page * (1 - alpha) + pen * alpha

    angle = float(rng.uniform(-2, 2))
    warp = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    page = cv2.warpAffine(page, warp, (width, height), borderMode=cv2.BORDER_REPLICATE)
    image = _photograph(page, rng)

    rows = sorted({w[1] for w in written})
    columns = sorted({w[2] for w in written})
    entries = []
    for text, row, column, symbols in written:
        moved = tuple((s, _warp_box(b, warp)) for s, b in symbols)
        # Fully blank rows and columns cannot be seen on the page, so they are not counted.
        entries.append(
            Entry(
                text, enclose([b for _, b in moved]), rows.index(row), columns.index(column), moved
            )
        )
    return Sheet(image, tuple(entries))


def make_sheets(digits: Digits, count: int, seed: int) -> list[Sheet]:
    """Generate ``count`` sheets. The same digits and seed give identical sheets."""
    return [make_sheet(digits, np.random.default_rng([seed, i])) for i in range(count)]


def enclose(boxes: list[Box]) -> Box:
    """Smallest box containing all ``boxes``."""
    a = np.array(boxes)
    return Box(*(float(v) for v in (*a[:, :2].min(axis=0), *a[:, 2:].max(axis=0))))


def _random_number(rng: np.random.Generator) -> str:
    whole = "".join(str(d) for d in rng.integers(0, 10, rng.integers(1, 5)))
    if rng.random() < 0.35:
        return whole[:3] + "." + "".join(str(d) for d in rng.integers(0, 10, rng.integers(1, 3)))
    return whole


def _write(
    ink: np.ndarray,
    text: str,
    cell: tuple[int, int, int, int],
    where: float,
    digits: Digits,
    by_label: list[np.ndarray],
    rng: np.random.Generator,
) -> list[tuple[str, Box]]:
    """Draw ``text`` into a cell of the ink layer and return each symbol's box.

    ``where`` places it between the left (0) and right (1) edge of the cell.
    """
    left, top, cell_w, cell_h = cell
    size = cell_h * rng.uniform(0.5, 0.68)
    glyphs = []
    for char in text:
        if char == ".":
            r = max(1.5, size * rng.uniform(0.05, 0.085))
            side = int(np.ceil(2 * r)) + 2
            dot = np.zeros((side, side), np.float32)
            centre = (int(side / 2 * 16), int(side / 2 * 16))
            cv2.circle(dot, centre, int(r * 16), 1.0, -1, cv2.LINE_AA, 4)
            glyphs.append(dot)
        else:
            source = digits.images[rng.choice(by_label[int(char)])]
            glyphs.append(_trim(source, size * rng.uniform(0.88, 1.1)))
    gaps = [size * rng.uniform(-0.02, 0.2) for _ in glyphs]
    total = sum(g.shape[1] for g in glyphs) + sum(gaps[1:])
    x = left + 6 + where * max(1.0, cell_w - 12 - total)
    baseline = top + cell_h / 2 + size / 2 + rng.uniform(-3, 3)
    out = []
    for char, glyph, gap in zip(text, glyphs, gaps, strict=True):
        if out:
            x += gap
        h, w = glyph.shape
        gx = min(max(round(x), 0), ink.shape[1] - w)
        gy = min(max(round(baseline - h + rng.uniform(-1.5, 1.5)), 0), ink.shape[0] - h)
        region = ink[gy : gy + h, gx : gx + w]
        np.maximum(region, glyph, out=region)
        out.append((char, Box(gx, gy, gx + w, gy + h)))
        x += w
    return out


def _trim(digit: np.ndarray, height: float) -> np.ndarray:
    """Cut a digit to its ink and scale it to ``height`` pixels."""
    ys, xs = np.nonzero(digit > 40)
    cut = digit[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.float32) / 255
    h = max(4, round(height))
    w = max(3, round(cut.shape[1] * h / cut.shape[0]))
    if w > 1.2 * h:  # a very flat digit: keep its shape, limit its width
        h, w = max(4, round(1.2 * h * cut.shape[0] / cut.shape[1])), round(1.2 * h)
    return np.clip(cv2.resize(cut, (w, h), interpolation=cv2.INTER_CUBIC), 0, 1)


def _paper(height: int, width: int, rng: np.random.Generator) -> np.ndarray:
    base = np.array([rng.uniform(205, 250), rng.uniform(220, 252), rng.uniform(225, 254)])
    return np.broadcast_to(base.astype(np.float32), (height, width, 3)).copy()


def _rule(
    page: np.ndarray,
    margin: int,
    n_rows: int,
    n_columns: int,
    row_h: int,
    col_w: int,
    rng: np.random.Generator,
) -> None:
    """Draw the table's grid lines."""
    shade = rng.uniform(90, 190)
    color = (min(shade + rng.uniform(0, 50), 255), shade, shade)
    thickness = int(rng.integers(1, 3))
    right, bottom = margin + n_columns * col_w, margin + n_rows * row_h
    for r in range(n_rows + 1):
        y = margin + r * row_h
        cv2.line(page, (margin, y), (right, y), color, thickness, cv2.LINE_AA)
    for c in range(n_columns + 1):
        x = margin + c * col_w
        cv2.line(page, (x, margin), (x, bottom), color, thickness, cv2.LINE_AA)


def _photograph(page: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Uneven light, slight blur and sensor noise."""
    h, w = page.shape[:2]
    direction = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[-1 : 1 : h * 1j, -1 : 1 : w * 1j].astype(np.float32)
    light = 1 - rng.uniform(0, 0.18) * (1 + np.cos(direction) * xx + np.sin(direction) * yy) / 2
    page = cv2.GaussianBlur(page * light[..., None], (0, 0), rng.uniform(0.3, 1.1))
    page = page + rng.normal(0, rng.uniform(1, 7), page.shape)
    return np.clip(page, 0, 255).astype(np.uint8)


def _warp_box(box: Box, warp: np.ndarray) -> Box:
    x1, y1, x2, y2 = box
    corners = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]]) @ warp.T
    return Box(*(float(v) for v in (*corners.min(axis=0), *corners.max(axis=0))))
