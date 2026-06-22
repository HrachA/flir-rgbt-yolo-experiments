"""Lightweight detector metrics for exported and fused predictions."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from .fusion_utils import iou_xyxy
from .yolo_format import parse_yolo_label


def load_ground_truth(labels_dir: Path, images_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Load YOLO ground truth keyed by image stem."""
    truth: dict[str, list[dict[str, Any]]] = {}
    images = {p.stem: p for p in images_dir.iterdir() if p.is_file()}
    for stem, image_path in images.items():
        with Image.open(image_path) as image:
            width, height = image.size
        truth[stem] = [{"category_id": b.class_id, "bbox_xyxy": [b.x, b.y, b.x + b.width, b.y + b.height]} for b in parse_yolo_label(labels_dir / f"{stem}.txt", width, height)]
    return truth


def _average_precision(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """101-point interpolated AP."""
    return float(np.mean([np.max(precisions[recalls >= r], initial=0.0) for r in np.linspace(0, 1, 101)]))


def evaluate_predictions(predictions: Iterable[dict[str, Any]], truth: dict[str, list[dict[str, Any]]], iou_thresholds: Iterable[float] = np.arange(0.5, 1.0, 0.05)) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Compute micro precision/recall plus COCO-style AP over classes and IoUs."""
    preds = list(predictions)
    classes = sorted({int(x["category_id"]) for values in truth.values() for x in values} | {int(x["category_id"]) for x in preds})
    thresholds = list(iou_thresholds)
    ap_rows: list[dict[str, float]] = []
    counts_50 = [0, 0, 0]  # tp, fp, fn
    for cls in classes:
        cls_truth = {key: [x for x in values if int(x["category_id"]) == cls] for key, values in truth.items()}
        total_gt = sum(map(len, cls_truth.values()))
        cls_preds = sorted((p for p in preds if int(p["category_id"]) == cls), key=lambda p: float(p["score"]), reverse=True)
        aps: list[float] = []
        for threshold in thresholds:
            matched: dict[str, set[int]] = defaultdict(set)
            tp, fp = [], []
            for pred in cls_preds:
                key = Path(str(pred["image_id"])).stem
                candidates = cls_truth.get(key, [])
                ious = [iou_xyxy(pred["bbox_xyxy"], gt["bbox_xyxy"]) if i not in matched[key] else -1 for i, gt in enumerate(candidates)]
                best = int(np.argmax(ious)) if ious else -1
                is_tp = best >= 0 and ious[best] >= threshold
                if is_tp:
                    matched[key].add(best)
                tp.append(float(is_tp)); fp.append(float(not is_tp))
            cum_tp, cum_fp = np.cumsum(tp), np.cumsum(fp)
            recalls = cum_tp / max(total_gt, 1)
            precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1)
            aps.append(_average_precision(recalls, precisions) if total_gt else 0.0)
            if abs(threshold - 0.5) < 1e-6:
                counts_50[0] += int(cum_tp[-1]) if len(cum_tp) else 0
                counts_50[1] += int(cum_fp[-1]) if len(cum_fp) else 0
                counts_50[2] += total_gt - (int(cum_tp[-1]) if len(cum_tp) else 0)
        ap_rows.append({"class_id": cls, "ap50": aps[0], "map50_95": float(np.mean(aps)), "ground_truth": total_gt})
    tp, fp, fn = counts_50
    metrics = {
        "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
        "map50": float(np.mean([r["ap50"] for r in ap_rows])) if ap_rows else 0.0,
        "map50_95": float(np.mean([r["map50_95"] for r in ap_rows])) if ap_rows else 0.0,
        "true_positives": tp, "false_positives": fp, "false_negatives": fn,
    }
    return metrics, ap_rows

