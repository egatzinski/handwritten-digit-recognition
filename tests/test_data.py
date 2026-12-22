from __future__ import annotations

import hashlib

import numpy as np
import pytest

from digitsheet.data import CLASSES, fetch, make_sheet, make_sheets, parse_idx


def test_parse_idx():
    raw = b"\x00\x00\x08\x02" + (2).to_bytes(4, "big") + (3).to_bytes(4, "big") + bytes(range(6))
    assert parse_idx(raw).tolist() == [[0, 1, 2], [3, 4, 5]]
    with pytest.raises(ValueError, match="IDX"):
        parse_idx(b"\x00\x00\x0d\x01")


def test_fetch_uses_the_cache_and_verifies_checksums(tmp_path):
    path = tmp_path / "f.bin"
    path.write_bytes(b"hello")
    good = hashlib.sha256(b"hello").hexdigest()
    assert fetch("https://example.invalid/f", path, good) == path
    with pytest.raises(ValueError, match="checksum"):
        fetch("https://example.invalid/f", path, "0" * 64)


def test_sheets_are_reproducible(digits):
    a, b = make_sheets(digits, 2, seed=5), make_sheets(digits, 2, seed=5)
    assert all(
        np.array_equal(x.image, y.image) and x.entries == y.entries
        for x, y in zip(a, b, strict=True)
    )
    assert make_sheets(digits, 1, seed=6)[0].entries != a[0].entries


def test_annotations_match_what_is_written(digits):
    for sheet in make_sheets(digits, 5, seed=0):
        height, width = sheet.image.shape[:2]
        for entry in sheet.entries:
            assert "".join(char for char, _ in entry.symbols) == entry.text
            assert set(entry.text) <= set(CLASSES)
            assert 0 <= entry.box.x1 < entry.box.x2 <= width
            assert 0 <= entry.box.y1 < entry.box.y2 <= height
            centres = [box.center[0] for _, box in entry.symbols]
            assert centres == sorted(centres)


def test_symbol_boxes_contain_ink(digits):
    sheet = make_sheet(digits, np.random.default_rng(1))
    paper = np.median(sheet.image.mean(axis=2))
    for entry in sheet.entries:
        for _, box in entry.symbols:
            x1, y1, x2, y2 = (round(v) for v in box)
            assert sheet.image[y1:y2, x1:x2].mean(axis=2).min() < paper - 40


def test_table_has_every_value_in_its_place(digits):
    sheet = make_sheet(digits, np.random.default_rng(2))
    table = sheet.table()
    assert len({len(row) for row in table}) == 1
    for entry in sheet.entries:
        assert table[entry.row][entry.column] == entry.text
