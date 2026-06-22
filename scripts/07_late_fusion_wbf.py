#!/usr/bin/env python
"""Fuse RGB and thermal predictions, evaluate them, and render examples."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset_utils import list_images, pair_key
from src.fusion_utils import classwise_nms, simple_weighted_fusion
from src.metrics_utils import evaluate_predictions, load_ground_truth
from src.visualization import draw_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb-preds", type=Path, required=True)
    parser.add_argument("--thermal-preds", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=["wbf", "confidence_average", "nms"], default="wbf")
    parser.add_argument("--iou-threshold", type=float, default=0.55)
    parser.add_argument("--skip-box-threshold", type=float, default=0.001)
    parser.add_argument("--rgb-weight", type=float, default=1.0)
    parser.add_argument("--thermal-weight", type=float, default=1.0)
    parser.add_argument("--visual-examples", type=int, default=20)
    return parser.parse_args()


def load_predictions(path: Path) -> list[dict]:
    """Load the JSON schema produced by 06_predict_export.py."""
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, list):
        raise ValueError(f"Expected a JSON list: {path}")
    for pred in value:
        if "bbox_xyxy" not in pred and "bbox" in pred:
            x, y, width, height = pred["bbox"]
            pred["bbox_xyxy"] = [x, y, x + width, y + height]
    return value


def canonicalize_ids(predictions: list[dict], canonical: dict[str, str]) -> list[dict]:
    """Map differently suffixed RGB/thermal IDs to RGB image stems."""
    output = []
    for pred in predictions:
        key = pair_key(Path(str(pred.get("file_name", pred["image_id"]))))
        if key in canonical:
            pred = {**pred, "image_id": canonical[key]}
        output.append(pred)
    return output


def ensemble_wbf(rgb: list[dict], thermal: list[dict], args: argparse.Namespace) -> list[dict]:
    """Use ensemble-boxes WBF per image, normalized by recorded dimensions."""
    from ensemble_boxes import weighted_boxes_fusion
    grouped_rgb, grouped_thermal = defaultdict(list), defaultdict(list)
    for pred in rgb: grouped_rgb[str(pred["image_id"])].append(pred)
    for pred in thermal: grouped_thermal[str(pred["image_id"])].append(pred)
    output = []
    for image_id in sorted(set(grouped_rgb) | set(grouped_thermal)):
        groups = [grouped_rgb[image_id], grouped_thermal[image_id]]
        sample = next((p for group in groups for p in group), None)
        width, height = float(sample.get("image_width", 1)), float(sample.get("image_height", 1))
        boxes, scores, labels = [], [], []
        for group in groups:
            boxes.append([[max(0, p["bbox_xyxy"][0] / width), max(0, p["bbox_xyxy"][1] / height), min(1, p["bbox_xyxy"][2] / width), min(1, p["bbox_xyxy"][3] / height)] for p in group])
            scores.append([float(p["score"]) for p in group]); labels.append([int(p["category_id"]) for p in group])
        fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(boxes, scores, labels, weights=[args.rgb_weight, args.thermal_weight], iou_thr=args.iou_threshold, skip_box_thr=args.skip_box_threshold)
        for box, score, cls in zip(fused_boxes, fused_scores, fused_labels):
            xyxy = [float(box[0] * width), float(box[1] * height), float(box[2] * width), float(box[3] * height)]
            output.append({"image_id": image_id, "category_id": int(cls), "bbox_xyxy": xyxy, "bbox": [xyxy[0], xyxy[1], xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]], "score": float(score), "image_width": int(width), "image_height": int(height)})
    return output


def main() -> None:
    """Load, align, fuse, evaluate, and visualize predictions."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    for path in (args.rgb_preds, args.thermal_preds, args.labels, args.images):
        if not path.exists(): raise SystemExit(f"Input not found: {path}")
    image_paths = list_images(args.images)
    canonical = {pair_key(path): path.stem for path in image_paths}
    rgb = canonicalize_ids(load_predictions(args.rgb_preds), canonical)
    thermal = canonicalize_ids(load_predictions(args.thermal_preds), canonical)
    if args.method == "nms":
        fused = classwise_nms(rgb + thermal, args.iou_threshold)
    elif args.method == "confidence_average":
        fused = simple_weighted_fusion(rgb, thermal, args.rgb_weight, args.thermal_weight, args.iou_threshold, "average")
    else:
        try:
            fused = ensemble_wbf(rgb, thermal, args)
        except ImportError:
            logging.warning("ensemble-boxes is unavailable; using the built-in weighted IoU fallback")
            fused = simple_weighted_fusion(rgb, thermal, args.rgb_weight, args.thermal_weight, args.iou_threshold, "average")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "fused_predictions.json").write_text(json.dumps(fused, indent=2), encoding="utf-8")
    truth = load_ground_truth(args.labels, args.images)
    metrics, per_class = evaluate_predictions(fused, truth)
    pd.DataFrame([{**metrics, "method": args.method, "rgb_predictions": len(rgb), "thermal_predictions": len(thermal), "fused_predictions": len(fused)}]).to_csv(args.output / "fusion_metrics.csv", index=False)
    pd.DataFrame(per_class).to_csv(args.output / "fusion_metrics_per_class.csv", index=False)
    grouped = defaultdict(list)
    for pred in fused: grouped[Path(str(pred["image_id"])).stem].append(pred)
    for image_path in tqdm(image_paths[: args.visual_examples], desc="Visualizing"):
        draw_predictions(image_path, grouped[image_path.stem], args.output / "visualizations" / image_path.name)
    logging.info("Saved %d fused predictions and metrics to %s", len(fused), args.output)


if __name__ == "__main__":
    main()

