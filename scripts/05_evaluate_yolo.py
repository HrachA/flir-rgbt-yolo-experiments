#!/usr/bin/env python
"""Evaluate YOLO weights and export aggregate and per-class metrics."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data-yaml", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=Path("runs/eval"))
    return parser.parse_args()


def main() -> None:
    """Use Ultralytics validation and save portable CSV metrics."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if not args.weights.exists() or not args.data_yaml.exists():
        raise SystemExit("Weights and data YAML must both exist")
    from ultralytics import YOLO
    model = YOLO(str(args.weights))
    name = args.output.stem
    metrics = model.val(data=str(args.data_yaml), split=args.split, imgsz=args.imgsz, batch=args.batch, device=args.device, project=str(args.project), name=name, plots=True, exist_ok=True)
    box = metrics.box
    row = {"model": str(args.weights), "data": str(args.data_yaml), "split": args.split, "precision": float(box.mp), "recall": float(box.mr), "map50": float(box.map50), "map50_95": float(box.map)}
    try:
        row.update({"params": int(sum(p.numel() for p in model.model.parameters())), "gflops": float(model.info(verbose=False)[3])})
    except Exception as exc:
        logging.warning("Could not obtain model complexity: %s", exc)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(args.output, index=False)
    per_class = [{"class_id": i, "class_name": model.names.get(i, str(i)), "ap50": float(box.ap50[i]), "map50_95": float(box.maps[i])} for i in range(len(box.ap50))]
    pd.DataFrame(per_class).to_csv(args.output.with_name(args.output.stem + "_per_class.csv"), index=False)
    logging.info("Saved %s; plots/confusion matrix are under %s/%s", args.output, args.project, name)


if __name__ == "__main__":
    main()

