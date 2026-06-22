#!/usr/bin/env python
"""Run a failure-tolerant batch of Ultralytics experiments from YAML."""
from __future__ import annotations

import argparse
import csv
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    parser.add_argument("--only", nargs="*", help="Optional experiment names to run")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Expand seeds, invoke the single-run script, and continue after failures."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    config = load_yaml(args.config)
    defaults = config.get("defaults", {})
    status_rows = []
    trainer = Path(__file__).with_name("03_train_yolo.py")
    for experiment in config.get("experiments", []):
        merged = {**defaults, **experiment}
        if args.only and merged["name"] not in args.only:
            continue
        for seed in merged.get("seeds", [merged.get("seed", 0)]):
            run_name = f"{merged['name']}_seed{seed}"
            command = [sys.executable, str(trainer), "--data-yaml", str(merged["data"]), "--model", str(merged["model"]), "--imgsz", str(merged["imgsz"]), "--epochs", str(merged["epochs"]), "--batch", str(merged["batch"]), "--device", str(merged["device"]), "--project", str(merged["project"]), "--name", run_name, "--seed", str(seed)]
            logging.info("Running: %s", " ".join(command))
            return_code, error = 0, ""
            if not args.dry_run:
                try:
                    return_code = subprocess.run(command, check=False).returncode
                except Exception as exc:
                    return_code, error = -1, repr(exc)
            status_rows.append({"experiment": merged["name"], "run_name": run_name, "seed": seed, "return_code": return_code, "status": "ok" if return_code == 0 else "failed", "error": error, "timestamp_utc": datetime.now(timezone.utc).isoformat()})
    output = Path(defaults.get("project", "runs/train")) / "batch_status.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=status_rows[0].keys() if status_rows else ["experiment"]); writer.writeheader(); writer.writerows(status_rows)
    failures = sum(row.get("status") == "failed" for row in status_rows)
    logging.info("Batch complete: %d runs, %d failures; status: %s", len(status_rows), failures, output)


if __name__ == "__main__":
    main()

