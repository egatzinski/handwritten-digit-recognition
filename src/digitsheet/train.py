"""Train the three models and export them to ONNX. Needs ``requirements-train.txt``.

* ``detector.onnx``: YOLOv8n that finds whole numbers on a page.
* ``recogniser.onnx``: YOLOv8n that finds and classifies characters in a cropped number.
* ``mnist_cnn.onnx``: the dissertation's LeNet-style baseline, trained on MNIST only.
"""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

from digitsheet.data import CLASSES, Digits, Sheet, load_mnist, make_sheets
from digitsheet.geometry import Box, crop
from digitsheet.recognise import CROP_PADDING

log = logging.getLogger(__name__)

TRAIN_SEED, VAL_SEED = 1, 2
DETECTOR_SIZE, RECOGNISER_SIZE = 640, 256


def yolo_label(class_id: int, box: Box, width: int, height: int) -> str:
    """One line of a YOLO label file: class, centre and size relative to the image."""
    x1, x2 = np.clip([box.x1, box.x2], 0, width) / width
    y1, y2 = np.clip([box.y1, box.y2], 0, height) / height
    return f"{class_id} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def _save_example(root: Path, split: str, name: str, image: np.ndarray, labels: list[str]) -> None:
    for kind in ("images", "labels"):
        (root / kind / split).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(root / "images" / split / f"{name}.png"), image)
    text = "\n".join(labels) + "\n"
    (root / "labels" / split / f"{name}.txt").write_text(text, encoding="utf-8")


def _save_config(root: Path, names: Iterable[str]) -> Path:
    config = {
        "path": root.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "names": dict(enumerate(names)),
    }
    path = root / "data.yaml"
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")  # JSON is valid YAML
    return path


def write_detection_data(root: Path, sheets: dict[str, list[Sheet]]) -> Path:
    """Write pages with one box per number. Returns the dataset config."""
    for split, pages in sheets.items():
        for i, sheet in enumerate(pages):
            h, w = sheet.image.shape[:2]
            labels = [yolo_label(0, e.box, w, h) for e in sheet.entries]
            _save_example(root, split, f"{i:05d}", sheet.image, labels)
    return _save_config(root, ["number"])


def write_recognition_data(root: Path, sheets: dict[str, list[Sheet]], seed: int = 0) -> Path:
    """Write cropped numbers with one box per character. Returns the dataset config.

    The crops are jittered by a few pixels, because the detector's boxes are never perfect.
    """
    rng = np.random.default_rng(seed)
    for split, pages in sheets.items():
        for i, sheet in enumerate(pages):
            for j, entry in enumerate(sheet.entries):
                jitter = rng.uniform(-3, 3, 4)
                box = Box(*(np.array(entry.box.pad(CROP_PADDING)) + jitter))
                image = crop(sheet.image, box)
                h, w = image.shape[:2]
                left, top = max(int(np.floor(box.x1)), 0), max(int(np.floor(box.y1)), 0)
                labels = [
                    yolo_label(
                        CLASSES.index(char),
                        Box(b.x1 - left, b.y1 - top, b.x2 - left, b.y2 - top),
                        w,
                        h,
                    )
                    for char, b in entry.symbols
                ]
                _save_example(root, split, f"{i:05d}_{j:02d}", image, labels)
    return _save_config(root, CLASSES)


def train_yolo(config: Path, size: int, epochs: int, batch: int, name: str, out: Path) -> None:
    """Fine-tune YOLOv8n on ``config`` and export the best epoch to ``out``."""
    from ultralytics import YOLO

    model = YOLO("yolov8n.pt")
    model.train(
        data=str(config),
        imgsz=size,
        epochs=epochs,
        batch=batch,
        project=str(Path("runs").resolve()),
        name=name,
        exist_ok=True,
        device="cpu",
        workers=2,
        seed=0,
        close_mosaic=max(1, epochs // 4),
        fliplr=0.0,  # the default mirrors half the images, and a mirrored digit is not a digit
        degrees=2.0,
        plots=False,
    )
    exported = YOLO(model.trainer.best).export(format="onnx", imgsz=size, simplify=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(exported, out)


def train_cnn(train: Digits, val: Digits, epochs: int, out: Path, seed: int = 0) -> float:
    """Train the MNIST baseline CNN and export it. Returns the validation accuracy.

    Architecture and settings follow the dissertation: two 5x5 convolutions (20 and 50
    filters) with max pooling, 500 hidden units, Adam, batches of 128.
    """
    import torch
    from torch import nn

    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Conv2d(1, 20, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(20, 50, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(50 * 7 * 7, 500), nn.ReLU(), nn.Linear(500, 10),
    )  # fmt: skip
    x, y = _tensors(train)
    x_val, y_val = _tensors(val)
    optimiser = torch.optim.Adam(model.parameters())
    loss_fn = nn.CrossEntropyLoss()
    accuracy = 0.0
    for epoch in range(epochs):
        model.train()
        for index in torch.randperm(len(x)).split(128):
            optimiser.zero_grad()
            loss_fn(model(x[index]), y[index]).backward()
            optimiser.step()
        model.eval()
        with torch.no_grad():
            predicted = torch.cat([model(part).argmax(1) for part in x_val.split(1000)])
        accuracy = float((predicted == y_val).float().mean())
        log.info("cnn epoch %d/%d: validation accuracy %.4f", epoch + 1, epochs, accuracy)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (torch.zeros(1, 1, 28, 28),),
        str(out),
        input_names=["digits"],
        output_names=["logits"],
        dynamic_axes={"digits": {0: "n"}, "logits": {0: "n"}},
        dynamo=False,
    )
    return accuracy


def _tensors(digits: Digits) -> tuple:
    import torch

    images = torch.from_numpy(digits.images.copy()).float()[:, None] / 255
    return images, torch.from_numpy(digits.labels.astype(np.int64))


def train_all(
    models_dir: Path,
    data_dir: Path,
    what: Iterable[str] = ("cnn", "detector", "recogniser"),
    n_sheets: int = 500,
    n_recognition_sheets: int = 160,
    epochs: int = 12,
    cnn_epochs: int = 20,
) -> None:
    """Generate the training data and train the requested models."""
    train, val = load_mnist("train", data_dir / "mnist"), load_mnist("val", data_dir / "mnist")
    if "cnn" in what:
        train_cnn(train, val, cnn_epochs, models_dir / "mnist_cnn.onnx")
    if "detector" in what:
        sheets = {
            "train": make_sheets(train, n_sheets, TRAIN_SEED),
            "val": make_sheets(val, n_sheets // 8, VAL_SEED),
        }
        config = write_detection_data(data_dir / "detection", sheets)
        train_yolo(config, DETECTOR_SIZE, epochs, 8, "detector", models_dir / "detector.onnx")
    if "recogniser" in what:
        sheets = {
            "train": make_sheets(train, n_recognition_sheets, TRAIN_SEED),
            "val": make_sheets(val, n_recognition_sheets // 8, VAL_SEED),
        }
        config = write_recognition_data(data_dir / "recognition", sheets)
        train_yolo(
            config, RECOGNISER_SIZE, epochs, 32, "recogniser", models_dir / "recogniser.onnx"
        )
