#!/usr/bin/env python
"""Create three-channel early-fusion images from paired prepared YOLO datasets."""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

import cv2
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_yaml, save_yaml
from src.dataset_utils import list_images, pair_images
from src.fusion_utils import fuse_images


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb-root", type=Path, required=True)
    parser.add_argument("--thermal-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--fusion-mode", choices=["thermal_3ch", "rgb_gray_thermal", "rgb_r_thermal", "pseudo_rgbt"], default="rgb_gray_thermal")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Pair prepared images per split, fuse pixels, and reuse RGB labels."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if not (args.rgb_root / "data.yaml").exists() or not (args.thermal_root / "data.yaml").exists():
        raise SystemExit("Both inputs must be prepared YOLO roots containing data.yaml")
    total = 0
    for split in ("train", "val", "test"):
        rgb_dir, thermal_dir = args.rgb_root / "images" / split, args.thermal_root / "images" / split
        if not rgb_dir.exists() or not thermal_dir.exists():
            continue
        pairs, missing_rgb, missing_thermal = pair_images(list_images(rgb_dir), list_images(thermal_dir))
        logging.info("%s: %d pairs, %d missing RGB, %d missing thermal", split, len(pairs), len(missing_rgb), len(missing_thermal))
        for rgb_path, thermal_path in tqdm(pairs, desc=f"Fusing {split}"):
            destination = args.output_root / "images" / split / f"{rgb_path.stem}.png"
            if destination.exists() and not args.overwrite:
                continue
            rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
            thermal = cv2.imread(str(thermal_path), cv2.IMREAD_UNCHANGED)
            fused = fuse_images(rgb, thermal, args.fusion_mode)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(destination), fused):
                raise OSError(f"Failed to write {destination}")
            source_label = args.rgb_root / "labels" / split / f"{rgb_path.stem}.txt"
            label_dest = args.output_root / "labels" / split / f"{rgb_path.stem}.txt"
            label_dest.parent.mkdir(parents=True, exist_ok=True)
            if source_label.exists():
                shutil.copy2(source_label, label_dest)
            else:
                label_dest.write_text("", encoding="utf-8")
                logging.warning("Missing RGB label: %s", source_label)
            total += 1
    source_data = load_yaml(args.rgb_root / "data.yaml")
    data = {"path": str(args.output_root.resolve()), "train": "images/train", "val": "images/val", "names": source_data.get("names", {})}
    if (args.output_root / "images" / "test").exists():
        data["test"] = "images/test"
    save_yaml(data, args.output_root / "data.yaml")
    logging.info("Created %d fusion images at %s", total, args.output_root)


if __name__ == "__main__":
    main()

