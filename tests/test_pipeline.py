from __future__ import annotations

import numpy as np
import pytest

from conftest import constant_yolo
from digitsheet.data import make_sheets
from digitsheet.geometry import Box, crop, iou, match_boxes
from digitsheet.pipeline import Cell, annotate, arrange, read_image, read_table, to_frame
from digitsheet.recognise import Reading
from digitsheet.yolo import YoloModel, letterbox


def test_geometry():
    a = Box(0, 0, 10, 10)
    assert iou(a, a) == 1
    assert iou(a, Box(5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert iou(a, Box(20, 20, 30, 30)) == 0
    assert crop(np.zeros((10, 10, 3)), Box(-5, -5, 4, 3)).shape == (3, 4, 3)
    assert crop(np.zeros((10, 10, 3)), Box(50, 50, 60, 60)).size > 0


def test_match_boxes_is_one_to_one_and_prefers_the_best_overlap():
    actual = [Box(0, 0, 10, 10), Box(20, 0, 30, 10)]
    predicted = [Box(1, 0, 11, 10), Box(0, 0, 10, 10), Box(50, 0, 60, 10)]
    assert match_boxes(predicted, actual) == {0: 1}


def test_letterbox_keeps_the_aspect_ratio():
    square, scale, (left, top) = letterbox(np.zeros((50, 100, 3), np.uint8), 64)
    assert square.shape == (64, 64, 3)
    assert (scale, left, top) == (0.64, 0, 16)
    assert square[0, 0, 0] == 114 and square[32, 32, 0] == 0


def test_yolo_maps_boxes_back_to_the_image_and_removes_duplicates(tmp_path):
    rows = [
        (32, 32, 20, 10, 0.9, 0.0),
        (33, 32, 20, 10, 0.0, 0.8),  # the same place as another class: suppressed
        (10, 20, 8, 8, 0.0, 0.7),
        (50, 40, 8, 8, 0.3, 0.0),  # below the confidence threshold
    ]
    model = YoloModel(constant_yolo(tmp_path / "m.onnx", 64, rows))
    found = model(np.zeros((64, 128, 3), np.uint8))
    assert [(d.class_id, round(d.confidence, 2)) for d in found] == [(0, 0.9), (1, 0.7)]
    assert found[0].box == pytest.approx((44, 22, 84, 42))


def test_yolo_without_detections_or_model_file(tmp_path):
    model = YoloModel(constant_yolo(tmp_path / "m.onnx", 64, [(5, 5, 2, 2, 0.1)]))
    assert model(np.zeros((64, 64, 3), np.uint8)) == []
    with pytest.raises(FileNotFoundError):
        YoloModel(tmp_path / "missing.onnx")


def test_arrange_recovers_generated_layouts(digits):
    sheets = make_sheets(digits, 40, seed=9)
    right = sum(
        arrange([e.box for e in s.entries]) == [(e.row, e.column) for e in s.entries]
        for s in sheets
    )
    assert right >= 38  # tilted pages with blank cells; crowded columns can still merge


def test_arrange_handles_tilt_blanks_and_nothing():
    tilt = 0.06
    boxes, expected = [], []
    for row in range(8):
        for column in range(5):
            if (row, column) == (2, 3):
                continue
            x, y = 200 * column, 45 * row
            left, top = x - tilt * y, y + tilt * x
            boxes.append(Box(left, top, left + 60, top + 28))
            expected.append((row, column))
    assert arrange(boxes) == expected
    assert arrange([]) == []


def test_to_frame_marks_unreadable_numbers():
    box = Box(0, 0, 1, 1)
    cells = [
        Cell(box, Reading("45", 0.64), 0.9, 0, 0),
        Cell(box, Reading("", 0.0), 0.9, 1, 1),
    ]
    assert to_frame(cells).to_numpy().tolist() == [["45 (0.64)", ""], ["", "? (0.00)"]]
    assert to_frame(cells, with_confidence=False).iloc[0, 0] == "45"
    assert to_frame([]).empty


def test_read_table_is_in_reading_order(tmp_path):
    rows = [(48, 48, 10, 8, 0.9), (16, 16, 10, 8, 0.8), (48, 16, 10, 8, 0.7)]
    detector = YoloModel(constant_yolo(tmp_path / "d.onnx", 64, rows))
    image = np.full((64, 64, 3), 255, np.uint8)
    cells = read_table(image, detector, lambda crop: Reading("7", 1.0))
    assert [(c.row, c.column) for c in cells] == [(0, 0), (0, 1), (1, 1)]
    assert annotate(image, cells).shape == image.shape


def test_read_image_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_image(tmp_path / "missing.png")
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="readable"):
        read_image(bad)
