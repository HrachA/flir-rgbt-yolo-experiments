#!/usr/bin/env python
"""Benchmark batch-one detector latency for PyTorch or ONNX YOLO models."""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.benchmark_utils import latency_summary
from src.dataset_utils import list_images


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    """Warm up the model, synchronize CUDA around timings, and write one CSV row."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    images = list_images(args.images)
    if not args.weights.exists() or not images: raise SystemExit("Weights must exist and image directory must contain supported images")
    from ultralytics import YOLO
    try:
        import torch
        cuda = torch.cuda.is_available() and str(args.device).lower() not in {"cpu", "mps"}
        sync = torch.cuda.synchronize if cuda else lambda: None
        if cuda: torch.cuda.reset_peak_memory_stats()
    except ImportError:
        torch, cuda, sync = None, False, lambda: None
    model = YOLO(str(args.weights))
    predict_args = {"imgsz": args.imgsz, "device": args.device, "verbose": False, "batch": 1}
    for index in range(args.warmup):
        model.predict(source=str(images[index % len(images)]), **predict_args)
    timings = []
    for index in range(args.iterations):
        sync(); start = time.perf_counter()
        model.predict(source=str(images[index % len(images)]), **predict_args)
        sync(); timings.append((time.perf_counter() - start) * 1000)
    row = {"model": str(args.weights), "format": args.weights.suffix.lower().lstrip("."), "device": args.device, "imgsz": args.imgsz, "batch": 1, **latency_summary(timings)}
    if cuda and torch is not None:
        row["cuda_peak_memory_mb"] = torch.cuda.max_memory_allocated() / (1024 ** 2)
    row["size_mb"] = args.weights.stat().st_size / (1024 ** 2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(args.output, index=False)
    logging.info("Mean %.3f ms | %.2f FPS | %s", row["latency_mean_ms"], row["fps"], args.output)


if __name__ == "__main__":
    main()

