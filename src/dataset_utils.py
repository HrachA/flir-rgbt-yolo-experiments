"""Dataset discovery, pairing, image inspection, and safe file operations."""
from __future__ import annotations

import logging
import os
import re
import shutil
from pathlib import Path
from typing import Iterable

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
THERMAL_HINTS = ("thermal", "infrared", "ir", "fir")
RGB_HINTS = ("rgb", "visible", "color")


def list_images(root: str | Path) -> list[Path]:
    """Recursively list supported images in deterministic order."""
    root = Path(root)
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def classify_modality(path: Path) -> str:
    """Infer modality from path tokens; returns rgb, thermal, or unknown."""
    text = "/".join(path.parts).lower()
    if any(re.search(rf"(^|[/_.-]){re.escape(h)}([/_.-]|$)", text) for h in THERMAL_HINTS):
        return "thermal"
    if any(re.search(rf"(^|[/_.-]){re.escape(h)}([/_.-]|$)", text) for h in RGB_HINTS):
        return "rgb"
    return "unknown"


def infer_split(path: Path, aliases: dict[str, list[str]] | None = None) -> str:
    """Infer train/val/test from complete path tokens."""
    aliases = aliases or {"train": ["train", "training"], "val": ["val", "valid", "validation"], "test": ["test", "testing"]}
    tokens = {x.lower() for part in path.parts for x in re.split(r"[^a-zA-Z0-9]+", part) if x}
    for split, names in aliases.items():
        if tokens.intersection(x.lower() for x in names):
            return split
    return "unspecified"


def pair_key(path: Path, remove_tokens: Iterable[str] = ("rgb", "thermal", "ir", "visible", "aligned")) -> str:
    """Normalize a filename into a conservative cross-modality pairing key."""
    value = path.stem.lower()
    for token in remove_tokens:
        value = re.sub(rf"(^|[_\-.]){re.escape(token.lower())}([_\-.]|$)", "_", value)
    return re.sub(r"[^a-z0-9]+", "", value)


def pair_images(rgb_images: Iterable[Path], thermal_images: Iterable[Path], remove_tokens: Iterable[str] = ()) -> tuple[list[tuple[Path, Path]], list[Path], list[Path]]:
    """Pair images by normalized basename, preserving duplicates as unmatched."""
    tokens = tuple(remove_tokens) or ("rgb", "thermal", "ir", "visible", "aligned")
    rgb_map: dict[str, list[Path]] = {}
    thermal_map: dict[str, list[Path]] = {}
    for path in rgb_images:
        rgb_map.setdefault(pair_key(path, tokens), []).append(path)
    for path in thermal_images:
        thermal_map.setdefault(pair_key(path, tokens), []).append(path)
    pairs: list[tuple[Path, Path]] = []
    missing_rgb: list[Path] = []
    missing_thermal: list[Path] = []
    for key in sorted(set(rgb_map) | set(thermal_map)):
        rgbs, thermals = rgb_map.get(key, []), thermal_map.get(key, [])
        pairs.extend(zip(rgbs, thermals))
        missing_thermal.extend(rgbs[len(thermals):])
        missing_rgb.extend(thermals[len(rgbs):])
    return pairs, missing_rgb, missing_thermal


def image_size(path: Path) -> tuple[int | None, int | None]:
    """Return width and height, or null values for unreadable images."""
    try:
        with Image.open(path) as image:
            return image.size
    except Exception as exc:  # corrupt files belong in the report, not a crash
        logging.warning("Cannot read image %s: %s", path, exc)
        return None, None


def discover_by_config(dataset_root: Path, configured: list[str], modality: str) -> list[Path]:
    """Use configured directories, otherwise modality hints, then an FLIR-friendly fallback."""
    if configured:
        images = [p for entry in configured for p in list_images(dataset_root / entry)]
        return sorted(set(images))
    all_images = list_images(dataset_root)
    selected = [p for p in all_images if classify_modality(p) == modality]
    if selected:
        return selected
    # Common FLIR layouts use RGB and thermal image dimensions when names are opaque.
    for path in all_images:
        width, height = image_size(path)
        if modality == "thermal" and (width, height) in {(640, 512), (640, 480)}:
            selected.append(path)
        elif modality == "rgb" and width and height and width >= 1000:
            selected.append(path)
    return sorted(set(selected))


def link_or_copy(source: Path, destination: Path, copy: bool = False) -> str:
    """Create a relative symlink by default; safely fall back to copying."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        return "exists"
    if not copy:
        try:
            destination.symlink_to(os.path.relpath(source.resolve(), destination.parent.resolve()))
            return "symlink"
        except OSError as exc:
            logging.warning("Symlink failed for %s (%s); copying instead", source, exc)
    shutil.copy2(source, destination)
    return "copy"

