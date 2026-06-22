#!/usr/bin/env python
"""Inspect an FLIR ADAS v2 tree and report image/annotation/pairing health."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_yaml
from src.dataset_utils import classify_modality, discover_by_config, image_size, infer_split, list_images, pair_images
from src.yolo_format import find_coco_annotations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/paths.yaml"))
    parser.add_argument("--output", type=Path, default=Path("outputs/dataset_inspection.csv"))
    return parser.parse_args()


def main() -> None:
    """Discover images and annotations, check pairs, and write a row-per-file CSV."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    root = args.dataset_root.expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Dataset root is not a directory: {root}")
    config = load_yaml(args.config) if args.config.exists() else {}
    aliases = config.get("split_aliases")
    rgb = discover_by_config(root, config.get("rgb_dirs", []), "rgb")
    thermal = discover_by_config(root, config.get("thermal_dirs", []), "thermal")
    all_images = list_images(root)
    known = set(rgb) | set(thermal)
    unknown = [p for p in all_images if p not in known]
    pairs, missing_rgb, missing_thermal = pair_images(rgb, thermal, config.get("pairing", {}).get("remove_tokens", []))
    pair_status = {p: "paired" for pair in pairs for p in pair}
    pair_status.update({p: "missing_rgb" for p in missing_rgb})
    pair_status.update({p: "missing_thermal" for p in missing_thermal})
    rows = []
    for path in tqdm(all_images, desc="Inspecting images"):
        width, height = image_size(path)
        modality = "rgb" if path in set(rgb) else "thermal" if path in set(thermal) else classify_modality(path)
        rows.append({"record_type": "image", "path": str(path.relative_to(root)), "modality": modality, "split": infer_split(path, aliases), "width": width, "height": height, "pair_status": pair_status.get(path, "unclassified"), "readable": width is not None})
    annotations = find_coco_annotations(root, config.get("annotation_files", []))
    yolo_labels = sorted(root.rglob("*.txt"))
    for path in annotations + yolo_labels:
        rows.append({"record_type": "annotation", "path": str(path.relative_to(root)), "modality": "", "split": infer_split(path, aliases), "width": None, "height": None, "pair_status": "", "readable": True})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    folders = sorted({str(p.parent.relative_to(root)) for p in all_images})
    print(f"Dataset root: {root}\nImage folders ({len(folders)}): " + ", ".join(folders[:30]))
    print(f"RGB: {len(rgb)} | thermal: {len(thermal)} | unknown: {len(unknown)}")
    print(f"COCO JSON: {len(annotations)} | text annotation candidates: {len(yolo_labels)}")
    print(f"Pairs: {len(pairs)} | missing RGB: {len(missing_rgb)} | missing thermal: {len(missing_thermal)}")
    if rows:
        sizes = pd.DataFrame(rows).query("record_type == 'image'").groupby(["modality", "width", "height"], dropna=False).size()
        print("Image sizes:\n", sizes.to_string())
    print(f"Saved report: {args.output.resolve()}")


if __name__ == "__main__":
    main()

