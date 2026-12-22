"""Run an exported YOLOv8 detector with ONNX Runtime.

Only the training script needs PyTorch and Ultralytics. Everything a user runs goes through
this small wrapper: letterbox the image, run the network, decode the boxes, suppress overlaps.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from digitsheet.geometry import Box

PAD_VALUE = 114


@dataclass(frozen=True)
class Detection:
    """One detected object."""

    box: Box
    confidence: float
    class_id: int


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Fit ``image`` into a ``size`` square, keeping its aspect ratio.

    Returns:
        ``(square, scale, (left, top))``; the last two map network boxes back to the image.
    """
    h, w = image.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)
    left, top = (size - new_w) // 2, (size - new_h) // 2
    square = np.full((size, size, 3), PAD_VALUE, np.uint8)
    square[top : top + new_h, left : left + new_w] = resized
    return square, scale, (left, top)


def decode(
    output: np.ndarray, scale: float, offset: tuple[int, int], min_confidence: float, max_iou: float
) -> list[Detection]:
    """Turn raw YOLOv8 output ``(4 + classes, anchors)`` into detections in image pixels.

    Overlap suppression ignores the class, because two characters cannot share one place.
    """
    scores = output[4:]
    class_ids = scores.argmax(axis=0)
    confidence = scores.max(axis=0)
    keep = confidence >= min_confidence
    if not keep.any():
        return []
    cx, cy, w, h = output[:4, keep]
    confidence, class_ids = confidence[keep], class_ids[keep]
    x1 = (cx - w / 2 - offset[0]) / scale
    y1 = (cy - h / 2 - offset[1]) / scale
    w, h = w / scale, h / scale
    boxes = np.stack([x1, y1, w, h], axis=1)
    kept = cv2.dnn.NMSBoxes(boxes.tolist(), confidence.tolist(), min_confidence, max_iou)
    return [
        Detection(
            Box(float(x1[i]), float(y1[i]), float(x1[i] + w[i]), float(y1[i] + h[i])),
            float(confidence[i]),
            int(class_ids[i]),
        )
        for i in np.asarray(kept, dtype=int).ravel()
    ]


class YoloModel:
    """An exported YOLOv8 model.

    Args:
        path: ``.onnx`` file.
        min_confidence: detections below this are dropped.
        max_iou: of two boxes overlapping more than this, only the more confident one is kept.
    """

    def __init__(self, path: str | Path, min_confidence: float = 0.5, max_iou: float = 0.5) -> None:
        if not Path(path).is_file():
            raise FileNotFoundError(f"model not found: {path}")
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.size = int(model_input.shape[-1])
        self.min_confidence = min_confidence
        self.max_iou = max_iou

    def __call__(self, image: np.ndarray) -> list[Detection]:
        """Detect objects in a BGR image."""
        square, scale, offset = letterbox(image, self.size)
        batch = square[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        output = self.session.run(None, {self.input_name: batch})[0][0]
        return decode(output, scale, offset, self.min_confidence, self.max_iou)
