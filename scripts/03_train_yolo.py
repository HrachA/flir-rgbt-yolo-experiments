#!/usr/bin/env python
"""Train one Ultralytics YOLO detector and persist reproducibility metadata."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import save_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-yaml", type=Path, required=True)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", type=Path, default=Path("runs/train"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def scalar_metrics(metrics: object) -> dict[str, float]:
    """Extract stable numeric Ultralytics metric keys across releases."""
    source = getattr(metrics, "results_dict", {}) or {}
    output = {}
    for key, value in source.items():
        try:
            output[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return output


def main() -> None:
    """Train and save the exact invocation plus resulting metrics/weights path."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if not args.data_yaml.exists():
        raise SystemExit(f"Dataset YAML not found: {args.data_yaml}")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Install requirements first: pip install -r requirements.txt") from exc
    used = vars(args).copy()
    used.update({"data_yaml": str(args.data_yaml.resolve()), "project": str(args.project)})
    expected_dir = args.project / args.name
    expected_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(used, expected_dir / "used_config.yaml")
    model = YOLO(args.model)
    results = model.train(data=str(args.data_yaml.resolve()), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch, device=args.device, project=str(args.project), name=args.name, seed=args.seed, workers=args.workers, patience=args.patience, deterministic=True, resume=args.resume, exist_ok=True)
    save_dir = Path(getattr(results, "save_dir", expected_dir))
    best = save_dir / "weights" / "best.pt"
    payload = {"best_weights": str(best.resolve()) if best.exists() else None, "save_dir": str(save_dir.resolve()), **scalar_metrics(results)}
    (save_dir / "final_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if save_dir != expected_dir:
        save_yaml(used, save_dir / "used_config.yaml")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

