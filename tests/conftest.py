from __future__ import annotations

import cv2
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from digitsheet.data import Digits


def fake_digits(per_class: int = 3) -> Digits:
    """Printed digits in MNIST format, so tests need no download."""
    images, labels = [], []
    for label in range(10):
        for k in range(per_class):
            image = np.zeros((28, 28), np.uint8)
            cv2.putText(image, str(label), (6, 22), k % 2, 0.8, 255, 2, cv2.LINE_AA)
            images.append(image)
            labels.append(label)
    return Digits(np.array(images), np.array(labels, np.uint8))


@pytest.fixture(scope="session")
def digits() -> Digits:
    return fake_digits()


def constant_yolo(path, size: int, rows: list[tuple[float, ...]]):
    """Save an ONNX model with YOLO's interface that always returns ``rows``.

    Each row is ``(cx, cy, w, h, score of class 0, score of class 1, ...)`` in network pixels.
    """
    output = np.array(rows, np.float32).T[None]
    graph = helper.make_graph(
        [
            helper.make_node("ReduceSum", ["images"], ["total"], keepdims=0),
            helper.make_node("Mul", ["total", "zero"], ["nothing"]),
            helper.make_node("Add", ["boxes", "nothing"], ["output"]),
        ],
        "constant",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, list(output.shape))],
        [
            numpy_helper.from_array(output, "boxes"),
            numpy_helper.from_array(np.float32(0), "zero"),
        ],
    )
    _save(graph, path)
    return path


def template_cnn(path, digits: Digits):
    """Save an ONNX classifier with the CNN's interface: nearest class mean."""
    means = np.stack([digits.images[digits.labels == d].mean(axis=0) for d in range(10)]) / 255
    weights = (2 * means.reshape(10, -1).T).astype(np.float32)
    bias = -(means.reshape(10, -1) ** 2).sum(axis=1).astype(np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("Flatten", ["digits"], ["flat"]),
            helper.make_node("Gemm", ["flat", "weights", "bias"], ["logits"]),
        ],
        "template",
        [helper.make_tensor_value_info("digits", TensorProto.FLOAT, ["n", 1, 28, 28])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["n", 10])],
        [numpy_helper.from_array(weights, "weights"), numpy_helper.from_array(bias, "bias")],
    )
    _save(graph, path)
    return path


def _save(graph, path) -> None:
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
