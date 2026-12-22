from __future__ import annotations

import shutil

import cv2
import numpy as np
import pytest

from conftest import constant_yolo, template_cnn
from digitsheet.geometry import Box
from digitsheet.recognise import (
    CnnRecogniser,
    Tesseract,
    YoloRecogniser,
    mnist_style,
    parse_tesseract_tsv,
    segment,
)


def printed(text: str) -> np.ndarray:
    image = np.full((60, 40 * len(text) + 20, 3), 240, np.uint8)
    x = 10
    for char in text:
        if char == ".":
            cv2.circle(image, (x + 4, 46), 3, (40, 40, 40), -1, cv2.LINE_AA)
            x += 14
        else:
            cv2.putText(image, char, (x, 48), 0, 1.4, (40, 40, 40), 3, cv2.LINE_AA)
            x += 36
    return image[:, : x + 10]


def test_yolo_recogniser_reads_left_to_right(tmp_path):
    def character(cx: float, class_id: int, score: float) -> tuple[float, ...]:
        return (cx, 32, 8, 12, *(score if i == class_id else 0.0 for i in range(11)))

    rows = [character(50, 3, 0.8), character(10, 1, 0.9), character(30, 10, 0.7)]
    read = YoloRecogniser(constant_yolo(tmp_path / "r.onnx", 64, rows))
    reading = read(np.zeros((64, 64, 3), np.uint8))
    assert reading.text == "1.3"
    assert reading.confidence == pytest.approx(0.8)


def test_segment_separates_digits_and_points():
    symbols = segment(printed("20.5"))
    assert [s is None for s in symbols] == [False, False, True, False]
    assert all(s.shape == (28, 28) for s in symbols if s is not None)
    assert segment(np.full((40, 80, 3), 255, np.uint8)) == []


def test_mnist_style_centres_the_digit():
    digit = np.zeros((40, 20), np.uint8)
    digit[:, :6] = 255
    m = cv2.moments(mnist_style(digit))
    assert m["m10"] / m["m00"] == pytest.approx(13.5, abs=0.6)
    assert m["m01"] / m["m00"] == pytest.approx(13.5, abs=0.6)


def test_cnn_recogniser_reads_a_number(tmp_path):
    from digitsheet.data import Digits

    images = np.stack([segment(printed(str(d)))[0] for d in range(10)])
    model = template_cnn(tmp_path / "cnn.onnx", Digits(images, np.arange(10)))
    read = CnnRecogniser(model)
    assert read(printed("402.7")).text == "402.7"
    assert read(np.full((40, 80, 3), 255, np.uint8)).text == ""


def test_parse_tesseract_tsv():
    tsv = (
        "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
        "4\t1\t1\t1\t1\t0\t5\t6\t70\t20\t-1\t\n"
        "5\t1\t1\t1\t1\t1\t5\t6\t30\t20\t91.5\t12.5\n"
    )
    assert parse_tesseract_tsv(tsv) == [("12.5", pytest.approx(0.915), Box(5, 6, 35, 26))]


def test_tesseract_missing():
    with pytest.raises(FileNotFoundError, match="install Tesseract"):
        Tesseract("no-such-program")


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract is not installed")
def test_tesseract_reads_print():
    assert Tesseract()(printed("482")).text == "482"
