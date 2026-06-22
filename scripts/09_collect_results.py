#!/usr/bin/env python
"""Collect experiment artifacts into paper-ready detection and efficiency tables."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search-roots", nargs="+", type=Path, default=[Path("outputs"), Path("runs")])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    return parser.parse_args()


def infer_tags(text: str) -> dict[str, str]:
    """Infer human-readable modality/fusion tags from artifact paths."""
    lower = text.lower()
    if "early" in lower: modality, fusion = "RGB+thermal", "early"
    elif "fusion" in lower or "late" in lower: modality, fusion = "RGB+thermal", "late"
    elif "thermal" in lower: modality, fusion = "thermal", "none"
    else: modality, fusion = "RGB", "none"
    dataset = "FLIR ADAS v2" if "flir" in lower else "unknown"
    return {"dataset": dataset, "modality": modality, "fusion_type": fusion}


def normalize_metrics(frame: pd.DataFrame, source: Path) -> pd.DataFrame:
    """Normalize common Ultralytics and project metric column names."""
    aliases = {"metrics/precision(B)": "precision", "metrics/recall(B)": "recall", "metrics/mAP50(B)": "map50", "metrics/mAP50-95(B)": "map50_95", "latency_mean_ms": "latency_ms"}
    frame = frame.rename(columns=aliases).copy()
    frame["source"] = str(source)
    for key, value in infer_tags(str(source)).items():
        if key not in frame: frame[key] = value
    if "model" not in frame: frame["model"] = source.parent.name or source.stem
    return frame


def main() -> None:
    """Scan result files, merge accuracy/latency, and rank by a transparent score."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    detection_frames, latency_frames = [], []
    for root in args.search_roots:
        if not root.exists(): continue
        for path in root.rglob("*.csv"):
            if any(token in path.stem for token in ("per_class", "summary_", "model_ranking")): continue
            try: frame = normalize_metrics(pd.read_csv(path), path)
            except Exception as exc:
                logging.warning("Skipping unreadable CSV %s: %s", path, exc); continue
            if {"map50", "map50_95"}.intersection(frame.columns): detection_frames.append(frame)
            if {"fps", "latency_ms", "latency_mean_ms"}.intersection(frame.columns): latency_frames.append(frame)
        for path in root.rglob("final_metrics.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                translated = {"precision": data.get("metrics/precision(B)"), "recall": data.get("metrics/recall(B)"), "map50": data.get("metrics/mAP50(B)"), "map50_95": data.get("metrics/mAP50-95(B)"), "model": path.parent.name}
                detection_frames.append(normalize_metrics(pd.DataFrame([translated]), path))
            except Exception as exc: logging.warning("Skipping %s: %s", path, exc)
    detection = pd.concat(detection_frames, ignore_index=True, sort=False) if detection_frames else pd.DataFrame(columns=["model", "dataset", "modality", "fusion_type", "precision", "recall", "map50", "map50_95"])
    latency = pd.concat(latency_frames, ignore_index=True, sort=False) if latency_frames else pd.DataFrame(columns=["model", "latency_ms", "fps"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detection.to_csv(args.output_dir / "summary_detection_metrics.csv", index=False)
    latency.to_csv(args.output_dir / "summary_latency.csv", index=False)
    # Match exact model strings when available; preserve unmatched accuracy rows.
    latency_subset = latency.drop_duplicates("model") if "model" in latency else latency
    combined = detection.merge(latency_subset, on="model", how="left", suffixes=("", "_latency")) if "model" in detection and "model" in latency_subset else detection
    desired = ["model", "dataset", "modality", "fusion_type", "precision", "recall", "map50", "map50_95", "params", "gflops", "size_mb", "latency_ms", "fps"]
    for column in desired:
        if column not in combined: combined[column] = np.nan
    combined[desired].to_csv(args.output_dir / "summary_accuracy_efficiency.csv", index=False)
    ranking = combined.copy()
    accuracy = pd.to_numeric(ranking.get("map50_95"), errors="coerce")
    latency_values = pd.to_numeric(ranking.get("latency_ms"), errors="coerce")
    efficiency = 1 - (latency_values - latency_values.min()) / max(latency_values.max() - latency_values.min(), 1e-9) if latency_values.notna().any() else 0
    ranking["ranking_score"] = accuracy.fillna(0) * 0.8 + pd.Series(efficiency, index=ranking.index).fillna(0) * 0.2
    ranking.sort_values("ranking_score", ascending=False).to_csv(args.output_dir / "model_ranking.csv", index=False)
    logging.info("Collected %d detection and %d latency rows into %s", len(detection), len(latency), args.output_dir)


if __name__ == "__main__":
    main()
