#!/usr/bin/env python
"""Prepare RGB-only and/or thermal-only FLIR data in Ultralytics YOLO layout."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_yaml, save_yaml
from src.dataset_utils import discover_by_config, infer_split, link_or_copy, pair_key
from src.yolo_format import Box, find_coco_annotations, load_coco, to_yolo, validate_box


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("prepared"))
    parser.add_argument("--mode", choices=["rgb", "thermal", "both"], default="both")
    parser.add_argument("--config", type=Path, default=Path("configs/paths.yaml"))
    parser.add_argument("--copy", action="store_true", help="Copy images instead of attempting symlinks")
    parser.add_argument("--default-split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--val-fraction", type=float, default=0.2, help="Deterministic fallback split when no split is encoded")
    return parser.parse_args()


def load_annotation_index(files: list[Path], remove_tokens: list[str]) -> tuple[dict[str, list[tuple[list[Box], tuple[int, int], str]]], dict[int, str]]:
    """Index annotations by filename and normalized cross-spectral key."""
    index: dict[str, list[tuple[list[Box], tuple[int, int], str]]] = defaultdict(list)
    names: dict[int, str] = {}
    for path in files:
        boxes, file_names, sizes = load_coco(path)
        if names and file_names != names:
            logging.warning("Class mapping in %s differs from earlier files; using the first mapping", path)
        names = names or file_names
        split = infer_split(path)
        for basename, values in boxes.items():
            payload = (values, sizes.get(basename, (0, 0)), split)
            index[basename.lower()].append(payload)
            index[pair_key(Path(basename), remove_tokens)].append(payload)
    return index, names


def choose_annotation(image: Path, index: dict[str, list[tuple[list[Box], tuple[int, int], str]]], remove_tokens: list[str]) -> tuple[list[Box], tuple[int, int], str] | None:
    """Prefer an exact filename match, then an unambiguous paired-stem match."""
    exact = index.get(image.name.lower(), [])
    candidates = exact or index.get(pair_key(image, remove_tokens), [])
    if not candidates:
        return None
    if len(candidates) > 1:
        logging.debug("Multiple annotation candidates for %s; selecting the first", image)
    return candidates[0]


def prepare_modality(modality: str, images: list[Path], output_root: Path, index: dict[str, list[tuple[list[Box], tuple[int, int], str]]], names: dict[int, str], config: dict, args: argparse.Namespace) -> None:
    """Create one YOLO dataset and log invalid or missing annotations."""
    destination = output_root / f"flir_{modality}"
    invalid_rows: list[dict[str, object]] = []
    counts: dict[str, int] = defaultdict(int)
    used_names: set[str] = set()
    remove_tokens = config.get("pairing", {}).get("remove_tokens", [])
    aliases = config.get("split_aliases")
    for image_path in tqdm(images, desc=f"Preparing {modality}"):
        annotation = choose_annotation(image_path, index, remove_tokens)
        split = infer_split(image_path, aliases)
        if split == "unspecified" and annotation and annotation[2] != "unspecified":
            split = annotation[2]
        if split == "unspecified":
            digest = hashlib.sha1(image_path.stem.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") / (2**32)
            split = "val" if bucket < args.val_fraction else args.default_split
        with Image.open(image_path) as image:
            width, height = image.size
        stem = image_path.stem
        if stem in used_names:
            suffix = hashlib.sha1(str(image_path).encode("utf-8")).hexdigest()[:8]
            stem = f"{stem}_{suffix}"
        used_names.add(stem)
        image_dest = destination / "images" / split / f"{stem}{image_path.suffix.lower()}"
        label_dest = destination / "labels" / split / f"{stem}.txt"
        link_or_copy(image_path, image_dest, args.copy)
        lines: list[str] = []
        if annotation is None:
            invalid_rows.append({"image": str(image_path), "reason": "annotation_not_found", "box": ""})
        else:
            boxes, source_size, _ = annotation
            source_width, source_height = source_size
            scale_x = width / source_width if source_width else 1.0
            scale_y = height / source_height if source_height else 1.0
            for box in boxes:
                scaled = Box(box.class_id, box.x * scale_x, box.y * scale_y, box.width * scale_x, box.height * scale_y)
                valid = validate_box(scaled, width, height)
                if valid is None:
                    invalid_rows.append({"image": str(image_path), "reason": "invalid_box", "box": repr(box)})
                    continue
                lines.append(to_yolo(valid, width, height))
        label_dest.parent.mkdir(parents=True, exist_ok=True)
        label_dest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        counts[split] += 1
    data = {"path": str(destination.resolve()), "train": "images/train", "val": "images/val", "names": names or {0: "person", 1: "bicycle", 2: "car"}}
    if counts.get("test"):
        data["test"] = "images/test"
    save_yaml(data, destination / "data.yaml")
    (destination / "class_mapping.json").write_text(json.dumps(data["names"], indent=2), encoding="utf-8")
    with (destination / "invalid_annotations.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image", "reason", "box"]); writer.writeheader(); writer.writerows(invalid_rows)
    logging.info("Prepared %s: %s; issues=%d", destination, dict(counts), len(invalid_rows))


def main() -> None:
    """Load robust path configuration and prepare requested modalities."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    root = args.dataset_root.expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Dataset root is not a directory: {root}")
    config = load_yaml(args.config) if args.config.exists() else {}
    annotations = find_coco_annotations(root, config.get("annotation_files", []))
    if not annotations:
        raise SystemExit("No COCO-style annotation JSON was found. Set annotation_files in configs/paths.yaml. Existing YOLO labels are not converted automatically.")
    remove_tokens = config.get("pairing", {}).get("remove_tokens", [])
    index, names = load_annotation_index(annotations, remove_tokens)
    modalities = [args.mode] if args.mode != "both" else ["rgb", "thermal"]
    for modality in modalities:
        images = discover_by_config(root, config.get(f"{modality}_dirs", []), modality)
        if not images:
            logging.error("No %s images found; configure %s_dirs in %s", modality, modality, args.config)
            continue
        prepare_modality(modality, images, args.output_root, index, names, config, args)


if __name__ == "__main__":
    main()
