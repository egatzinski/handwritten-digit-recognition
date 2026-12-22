from __future__ import annotations

import pandas as pd
import pytest

from conftest import constant_yolo, template_cnn
from digitsheet import cli
from digitsheet.data import make_sheets
from digitsheet.evaluate import edit_distance, evaluate, score_sheet, summarise
from digitsheet.pipeline import Cell
from digitsheet.recognise import Reading
from digitsheet.train import write_detection_data, write_recognition_data
from digitsheet.yolo import YoloModel


def test_edit_distance():
    assert edit_distance("", "12") == 2
    assert edit_distance("12.5", "125") == 1
    assert edit_distance("1234", "1934") == 1


def perfect(sheet) -> list[Cell]:
    return [Cell(e.box, Reading(e.text, 1.0), 1.0, e.row, e.column) for e in sheet.entries]


def test_perfect_reading_scores_perfectly(digits):
    sheets = make_sheets(digits, 3, seed=1)
    stats = summarise([score_sheet(s, perfect(s)) for s in sheets])
    assert stats["numbers_exact"] == stats["right_cell"] == stats["detection_precision"] == 1
    assert stats["character_error_rate"] == 0
    assert stats["numbers_exact_low"] == stats["numbers_exact_high"] == 1


def test_missed_and_misread_numbers_count_as_wrong(digits):
    sheet = make_sheets(digits, 1, seed=1)[0]
    cells = perfect(sheet)
    missing = cells.pop(0)
    first = cells[0]
    cells[0] = Cell(first.box, Reading(first.reading.text + "1", 1.0), 1.0, 0, 0)
    score = score_sheet(sheet, cells)
    assert score.detected == score.numbers - 1
    assert score.exact == score.numbers - 2
    assert score.character_errors == len(missing.reading.text) + 1


def test_evaluate_separates_reading_from_detection(digits, tmp_path):
    sheets = make_sheets(digits, 2, seed=1)
    truth = iter([e.text for s in sheets for e in s.entries])
    blind = YoloModel(constant_yolo(tmp_path / "d.onnx", 64, [(5, 5, 2, 2, 0.1)]))
    result = evaluate(sheets, blind, {"oracle": lambda crop: Reading(next(truth), 1.0)})
    exact = result.set_index("setting")["numbers_exact"]
    assert exact["true boxes"] == 1 and exact["pipeline"] == 0


def test_training_labels_stay_inside_the_image(digits, tmp_path):
    sheets = {"train": make_sheets(digits, 1, seed=0), "val": make_sheets(digits, 1, seed=1)}
    write_detection_data(tmp_path / "d", sheets)
    write_recognition_data(tmp_path / "r", sheets)
    for root, classes in (("d", 1), ("r", 11)):
        files = list((tmp_path / root / "labels").rglob("*.txt"))
        images = list((tmp_path / root / "images").rglob("*.png"))
        assert len(files) == len(images) > 0
        for file in files:
            for line in file.read_text().splitlines():
                class_id, cx, cy, w, h = (float(v) for v in line.split())
                assert 0 <= class_id < classes and w > 0 and h > 0
                assert cx - w / 2 >= -1e-5 and cx + w / 2 <= 1 + 1e-5
                assert cy - h / 2 >= -1e-5 and cy + h / 2 <= 1 + 1e-5


@pytest.fixture
def models(tmp_path, digits, monkeypatch):
    folder = tmp_path / "models"
    folder.mkdir()
    constant_yolo(folder / "detector.onnx", 64, [(16, 16, 12, 8, 0.9), (48, 16, 12, 8, 0.8)])
    character = (32, 32, 8, 12, *(0.75 if i == 7 else 0.0 for i in range(11)))
    constant_yolo(folder / "recogniser.onnx", 64, [character])
    template_cnn(folder / "mnist_cnn.onnx", digits)
    monkeypatch.setattr(cli, "load_mnist", lambda split, cache: digits)
    return str(folder)


def test_cli_generate_then_predict(models, tmp_path, capsys):
    sheet, out = tmp_path / "s.png", tmp_path / "out" / "t.csv"
    assert cli.main(["generate", "--out", str(sheet)]) == 0
    assert sheet.with_suffix(".csv").exists()
    drawn = tmp_path / "drawn.png"
    args = ["predict", str(sheet), "--models", models, "--out", str(out)]
    assert cli.main([*args, "--annotated", str(drawn)]) == 0
    assert out.read_text().strip() == "7 (0.75),7 (0.75)"
    assert drawn.exists()
    assert cli.main([*args, "--values-only"]) == 0
    assert out.read_text().strip() == "7,7"
    assert "2 numbers written" in capsys.readouterr().out


def test_cli_evaluate_writes_results(models, tmp_path):
    out = tmp_path / "r.csv"
    args = ["evaluate", "--sheets", "2", "--models", models, "--recognisers", "yolo", "cnn"]
    assert cli.main([*args, "--out", str(out)]) == 0
    assert len(pd.read_csv(out)) == 4


def test_cli_reports_errors_without_a_traceback(tmp_path, capsys):
    assert cli.main(["predict", str(tmp_path / "nope.png"), "--models", str(tmp_path)]) == 2
    assert "image not found" in capsys.readouterr().err
