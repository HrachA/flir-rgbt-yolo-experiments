#!/usr/bin/env python
"""Run YOLO inference and export labels, COCO-like JSON, and visualizations."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    return parser.parse_args()


def main() -> None:
    """Stream predictions to avoid retaining all rendered images in memory."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if not args.images.is_dir() or not args.weights.exists():
        raise SystemExit("Weights must exist and --images must be a directory")
    from ultralytics import YOLO
    model = YOLO(str(args.weights))
    labels_dir, visuals_dir = args.output / "labels", args.output / "visualizations"
    labels_dir.mkdir(parents=True, exist_ok=True); visuals_dir.mkdir(parents=True, exist_ok=True)
    predictions = []
    results = model.predict(source=str(args.images), imgsz=args.imgsz, device=args.device, conf=args.conf, iou=args.iou, stream=True, verbose=False)
    for result in tqdm(results, desc="Predicting"):
        image_path = Path(result.path)
        height, width = result.orig_shape
        label_lines = []
        if result.boxes is not None:
            xyxy = result.boxes.xyxy.cpu().numpy(); xywhn = result.boxes.xywhn.cpu().numpy(); confs = result.boxes.conf.cpu().numpy(); classes = result.boxes.cls.cpu().numpy().astype(int)
            for box, norm, score, cls in zip(xyxy, xywhn, confs, classes):
                x1, y1, x2, y2 = map(float, box)
                predictions.append({"image_id": image_path.stem, "file_name": image_path.name, "category_id": int(cls), "bbox": [x1, y1, x2 - x1, y2 - y1], "bbox_xyxy": [x1, y1, x2, y2], "score": float(score), "image_width": width, "image_height": height})
                label_lines.append(f"{cls} {norm[0]:.8f} {norm[1]:.8f} {norm[2]:.8f} {norm[3]:.8f} {score:.8f}")
        (labels_dir / f"{image_path.stem}.txt").write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")
        result.save(filename=str(visuals_dir / image_path.name))
    (args.output / "predictions.json").write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    (args.output / "metadata.json").write_text(json.dumps({"weights": str(args.weights), "images": str(args.images), "names": model.names}, indent=2), encoding="utf-8")
    logging.info("Saved %d predictions to %s", len(predictions), args.output)


if __name__ == "__main__":
    main()
