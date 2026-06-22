"""Image-level and prediction-level RGB-thermal fusion."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import cv2
import numpy as np


def normalize_thermal(image: np.ndarray) -> np.ndarray:
    """Convert 8/16-bit thermal data to contrast-normalized uint8."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    finite = np.nan_to_num(image.astype(np.float32))
    low, high = np.percentile(finite, (1, 99))
    if high <= low:
        return np.zeros(finite.shape, dtype=np.uint8)
    return np.clip((finite - low) * 255.0 / (high - low), 0, 255).astype(np.uint8)


def fuse_images(rgb: np.ndarray, thermal: np.ndarray, mode: str) -> np.ndarray:
    """Create a standard three-channel fusion image in BGR channel order."""
    if rgb is None or thermal is None:
        raise ValueError("Both RGB and thermal images must be readable")
    if rgb.ndim == 2:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2BGR)
    thermal8 = normalize_thermal(thermal)
    if thermal8.shape[:2] != rgb.shape[:2]:
        thermal8 = cv2.resize(thermal8, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    if mode == "thermal_3ch":
        return cv2.merge([thermal8] * 3)
    if mode == "rgb_gray_thermal":
        return cv2.merge([gray, thermal8, cv2.absdiff(gray, thermal8)])
    if mode == "rgb_r_thermal":
        red = rgb[:, :, 2]
        return cv2.merge([red, gray, thermal8])
    if mode == "pseudo_rgbt":
        # Luminance carries thermal contrast while chroma retains visible context.
        ycrcb = cv2.cvtColor(rgb, cv2.COLOR_BGR2YCrCb)
        mixed_y = cv2.addWeighted(ycrcb[:, :, 0], 0.45, thermal8, 0.55, 0)
        return cv2.cvtColor(cv2.merge([mixed_y, ycrcb[:, :, 1], ycrcb[:, :, 2]]), cv2.COLOR_YCrCb2BGR)
    raise ValueError(f"Unknown fusion mode: {mode}")


def iou_xyxy(a: list[float], b: list[float]) -> float:
    """Intersection over union for two absolute xyxy boxes."""
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def classwise_nms(predictions: list[dict[str, Any]], iou_threshold: float = 0.55) -> list[dict[str, Any]]:
    """Greedy class-wise NMS over COCO-like prediction dictionaries."""
    output: list[dict[str, Any]] = []
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for pred in predictions:
        grouped[(str(pred["image_id"]), int(pred["category_id"]))].append(pred)
    for group in grouped.values():
        pending = sorted(group, key=lambda p: float(p["score"]), reverse=True)
        while pending:
            best = pending.pop(0)
            output.append(best)
            pending = [p for p in pending if iou_xyxy(best["bbox_xyxy"], p["bbox_xyxy"]) < iou_threshold]
    return output


def simple_weighted_fusion(rgb: list[dict[str, Any]], thermal: list[dict[str, Any]], rgb_weight: float = 1.0, thermal_weight: float = 1.0, iou_threshold: float = 0.55, confidence_mode: str = "average") -> list[dict[str, Any]]:
    """Fuse matching boxes by weighted coordinates and retain unmatched boxes."""
    grouped: dict[tuple[str, int], list[tuple[dict[str, Any], float]]] = defaultdict(list)
    for pred in rgb:
        grouped[(str(pred["image_id"]), int(pred["category_id"]))].append((pred, rgb_weight))
    for pred in thermal:
        grouped[(str(pred["image_id"]), int(pred["category_id"]))].append((pred, thermal_weight))
    fused: list[dict[str, Any]] = []
    for group in grouped.values():
        pending = sorted(group, key=lambda item: float(item[0]["score"]), reverse=True)
        while pending:
            anchor, _ = pending[0]
            cluster = [item for item in pending if iou_xyxy(anchor["bbox_xyxy"], item[0]["bbox_xyxy"]) >= iou_threshold]
            cluster_ids = {id(item[0]) for item in cluster}
            pending = [item for item in pending if id(item[0]) not in cluster_ids]
            weights = np.array([weight * float(pred["score"]) for pred, weight in cluster])
            coords = np.array([pred["bbox_xyxy"] for pred, _ in cluster], dtype=float)
            box = np.average(coords, axis=0, weights=weights).tolist()
            scores = [float(pred["score"]) for pred, _ in cluster]
            score = sum(scores) / len(scores) if confidence_mode == "average" else max(scores)
            fused.append({**anchor, "bbox_xyxy": box, "bbox": [box[0], box[1], box[2] - box[0], box[3] - box[1]], "score": score})
    return fused

