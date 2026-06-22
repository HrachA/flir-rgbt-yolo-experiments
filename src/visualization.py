"""Prediction visualization helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import cv2


def draw_predictions(image_path: Path, predictions: Iterable[dict[str, Any]], destination: Path, names: dict[int, str] | None = None) -> None:
    """Draw absolute xyxy predictions and save a visualization."""
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")
    for pred in predictions:
        x1, y1, x2, y2 = map(int, pred["bbox_xyxy"])
        cls, score = int(pred["category_id"]), float(pred.get("score", 1.0))
        cv2.rectangle(image, (x1, y1), (x2, y2), (40, 220, 80), 2)
        cv2.putText(image, f"{(names or {}).get(cls, cls)} {score:.2f}", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 220, 80), 1, cv2.LINE_AA)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), image):
        raise OSError(f"Failed to write visualization: {destination}")
