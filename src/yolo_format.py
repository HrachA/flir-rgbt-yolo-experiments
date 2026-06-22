"""COCO/YOLO annotation loading and conversion helpers."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class Box:
    """One absolute xywh annotation."""
    class_id: int
    x: float
    y: float
    width: float
    height: float


def validate_box(box: Box, image_width: int, image_height: int) -> Box | None:
    """Clip an absolute xywh box to the image and reject degenerate geometry."""
    x1, y1 = max(0.0, box.x), max(0.0, box.y)
    x2 = min(float(image_width), box.x + box.width)
    y2 = min(float(image_height), box.y + box.height)
    if x2 <= x1 or y2 <= y1 or image_width <= 0 or image_height <= 0:
        return None
    return Box(box.class_id, x1, y1, x2 - x1, y2 - y1)


def to_yolo(box: Box, image_width: int, image_height: int) -> str:
    """Serialize absolute xywh into normalized YOLO class/center/size format."""
    cx = (box.x + box.width / 2) / image_width
    cy = (box.y + box.height / 2) / image_height
    return f"{box.class_id} {cx:.8f} {cy:.8f} {box.width / image_width:.8f} {box.height / image_height:.8f}"


def load_coco(path: str | Path) -> tuple[dict[str, list[Box]], dict[int, str], dict[str, tuple[int, int]]]:
    """Load COCO JSON keyed by basename and remap category IDs contiguously."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        data: dict[str, Any] = json.load(handle)
    categories = sorted(data.get("categories", []), key=lambda c: int(c["id"]))
    category_map = {int(item["id"]): index for index, item in enumerate(categories)}
    class_names = {index: str(item.get("name", item["id"])) for index, item in enumerate(categories)}
    images = {int(item["id"]): item for item in data.get("images", [])}
    boxes: dict[str, list[Box]] = {}
    sizes: dict[str, tuple[int, int]] = {}
    for item in images.values():
        name = Path(str(item["file_name"])).name
        boxes.setdefault(name, [])
        sizes[name] = (int(item.get("width", 0)), int(item.get("height", 0)))
    for ann in data.get("annotations", []):
        image = images.get(int(ann.get("image_id", -1)))
        bbox = ann.get("bbox", [])
        category = category_map.get(int(ann.get("category_id", -1)))
        if image is None or category is None or len(bbox) != 4 or ann.get("iscrowd", 0):
            continue
        name = Path(str(image["file_name"])).name
        boxes.setdefault(name, []).append(Box(category, *map(float, bbox)))
    return boxes, class_names, sizes


def find_coco_annotations(root: Path, configured: Iterable[str] = ()) -> list[Path]:
    """Find JSON files that structurally look like COCO detection annotations."""
    candidates = [root / p for p in configured] if configured else list(root.rglob("*.json"))
    valid: list[Path] = []
    for path in candidates:
        if path.is_dir():
            valid.extend(path.rglob("*.json"))
            continue
        try:
            with path.open("r", encoding="utf-8") as handle:
                sample = json.load(handle)
            if isinstance(sample, dict) and "images" in sample and "annotations" in sample:
                valid.append(path)
        except (OSError, json.JSONDecodeError) as exc:
            logging.debug("Ignoring non-COCO JSON %s: %s", path, exc)
    return sorted(set(valid))


def parse_yolo_label(path: Path, image_width: int, image_height: int) -> list[Box]:
    """Read normalized YOLO labels as absolute xywh boxes."""
    result: list[Box] = []
    if not path.exists():
        return result
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        try:
            cls, cx, cy, width, height = map(float, parts[:5])
            result.append(Box(int(cls), (cx - width / 2) * image_width, (cy - height / 2) * image_height, width * image_width, height * image_height))
        except (ValueError, IndexError):
            logging.warning("Invalid YOLO row %s:%d: %s", path, line_no, line)
    return result
