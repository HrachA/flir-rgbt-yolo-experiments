"""Latency statistics helpers."""
from __future__ import annotations

from typing import Iterable

import numpy as np


def latency_summary(milliseconds: Iterable[float]) -> dict[str, float]:
    """Summarize per-image latency measurements."""
    values = np.asarray(list(milliseconds), dtype=float)
    if not values.size:
        raise ValueError("No latency measurements were collected")
    mean = float(values.mean())
    return {"latency_mean_ms": mean, "latency_median_ms": float(np.median(values)), "latency_std_ms": float(values.std()), "latency_min_ms": float(values.min()), "latency_max_ms": float(values.max()), "fps": 1000.0 / mean if mean else float("inf"), "iterations": int(values.size)}

