"""Command-line interface: ``python -m digitsheet <command>``.

Commands:
    predict    turn a photo of a number table into a CSV file
    download   fetch the trained models from the GitHub release
    generate   write a synthetic sheet and its true values
    train      train the models from scratch (needs requirements-train.txt)
    evaluate   compare YOLO, the MNIST CNN and Tesseract on unseen synthetic sheets
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from digitsheet.data import fetch, load_mnist, make_sheet, make_sheets
from digitsheet.evaluate import evaluate
from digitsheet.pipeline import annotate, read_image, read_table, to_frame
from digitsheet.recognise import CnnRecogniser, Recogniser, Tesseract, YoloRecogniser
from digitsheet.yolo import YoloModel

RELEASE_URL = (
    "https://github.com/egatzinski/handwritten-digit-recognition/releases/download/v1.0.0/"
)
MODEL_CHECKSUMS = {
    "detector.onnx": "585b6ea86c179303bfa95203606b51749f3a17af8bddf29753ed8c6e85d599e0",
    "recogniser.onnx": "dbd031ff3129204e6f8af93e63fe20fded70bdffbce487230ca9e9f6f12c6ad9",
    "mnist_cnn.onnx": "75d07143b76d3839d660e986dbb09e3065b67865db7b1613c8a8c4fe5a44386c",
}
TEST_SEED = 3
"""Seed of the published test sheets; never used for training or validation."""


def _write_image(path: Path, image: np.ndarray) -> None:
    ok, data = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise ValueError(f"cannot write image {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.tobytes())


def _detector(args: argparse.Namespace) -> YoloModel:
    return YoloModel(args.models / "detector.onnx", args.min_confidence)


def _recogniser(name: str, args: argparse.Namespace) -> Recogniser:
    if name == "yolo":
        return YoloRecogniser(args.models / "recogniser.onnx", args.min_confidence)
    if name == "cnn":
        return CnnRecogniser(args.models / "mnist_cnn.onnx")
    return Tesseract(args.tesseract)


def cmd_predict(args: argparse.Namespace) -> int:
    """Photo in, CSV out."""
    image = read_image(args.image)
    cells = read_table(image, _detector(args), _recogniser(args.recogniser, args))
    if not cells:
        print("no numbers found", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    to_frame(cells, with_confidence=not args.values_only).to_csv(
        args.out, index=False, header=False
    )
    print(f"{len(cells)} numbers written to {args.out}")
    if args.annotated:
        _write_image(args.annotated, annotate(image, cells))
        print(f"annotated image written to {args.annotated}")
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    """Fetch and verify the published models."""
    for name, checksum in MODEL_CHECKSUMS.items():
        print(fetch(RELEASE_URL + name, args.models / name, checksum))
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    """Write one synthetic sheet made from MNIST test digits."""
    sheet = make_sheet(load_mnist("test", args.data / "mnist"), np.random.default_rng(args.seed))
    _write_image(args.out, sheet.image)
    truth = args.out.with_suffix(".csv")
    pd.DataFrame(sheet.table()).to_csv(truth, index=False, header=False)
    print(f"wrote {args.out} and its true values to {truth}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    """Train and export the models."""
    from digitsheet.train import train_all

    train_all(args.models, args.data, args.only, epochs=args.epochs, n_sheets=args.sheets)
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Reproduce the README's results table."""
    digits = load_mnist("test", args.data / "mnist")
    cnn = CnnRecogniser(args.models / "mnist_cnn.onnx")
    accuracy = float((cnn.classify(digits.images).argmax(axis=1) == digits.labels).mean())
    print(f"MNIST CNN on the {len(digits.labels):,} MNIST test digits: {accuracy:.2%}\n")
    recognisers = {name: _recogniser(name, args) for name in args.recognisers}
    sheets = make_sheets(digits, args.sheets, TEST_SEED)
    log = logging.getLogger(__name__)
    results = evaluate(sheets, _detector(args), recognisers, log.info, args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)
    print(results.round(3).to_string(index=False))
    print(f"\nwritten to {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m digitsheet",
        description="Turn photos of handwritten number tables into CSV files.",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    names = ["yolo", "cnn", "tesseract"]

    def command(name: str, func: object, summary: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=summary)
        p.add_argument("--models", type=Path, default=Path("models"), help="model folder")
        p.add_argument("--data", type=Path, default=Path("data"), help="download cache")
        p.set_defaults(func=func)
        return p

    def reading(p: argparse.ArgumentParser) -> None:
        p.add_argument("--min-confidence", type=float, default=0.5)
        p.add_argument("--tesseract", default="tesseract", help="Tesseract executable")

    p = command("predict", cmd_predict, "photo in, CSV out")
    p.add_argument("image", type=Path)
    p.add_argument("--out", type=Path, default=Path("table.csv"))
    p.add_argument("--annotated", type=Path, help="also save the image with the readings drawn on")
    p.add_argument("--recogniser", choices=names, default="yolo")
    p.add_argument("--values-only", action="store_true", help="leave the confidences out")
    reading(p)

    command("download", cmd_download, "fetch the trained models")

    p = command("generate", cmd_generate, "write a synthetic sheet and its true values")
    p.add_argument("--out", type=Path, default=Path("sheet.png"))
    p.add_argument("--seed", type=int, default=0)

    p = command("train", cmd_train, "train the models from scratch")
    models = ["cnn", "detector", "recogniser"]
    p.add_argument("--only", nargs="+", choices=models, default=models)
    p.add_argument("--epochs", type=int, default=12, help="epochs for the YOLO models")
    p.add_argument("--sheets", type=int, default=500, help="training pages for the detector")

    p = command("evaluate", cmd_evaluate, "compare the recognisers on unseen sheets")
    p.add_argument("--sheets", type=int, default=100)
    p.add_argument("--recognisers", nargs="+", choices=names, default=names)
    p.add_argument("--out", type=Path, default=Path("outputs/results.csv"))
    p.add_argument("--workers", type=int, default=4, help="sheets scored at the same time")
    reading(p)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    try:
        return args.func(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
