"""Cross-cutting utilities: logging, IO helpers, reproducibility."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np

_LOGGER_NAME = "credit_risk"


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a configured logger.

    A single root handler is installed the first time this is called.
    """
    logger = logging.getLogger(name or _LOGGER_NAME)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def set_global_seed(seed: int) -> None:
    """Seed every relevant RNG to make the pipeline reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    try:  # optional, only if installed
        import torch  # type: ignore

        torch.manual_seed(seed)
    except Exception:
        pass


def write_json(path: Path, payload: Any) -> None:
    """Write ``payload`` as pretty-printed JSON, creating parent dirs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=_json_default, ensure_ascii=False)


def read_json(path: Path) -> Any:
    """Load JSON from ``path``."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")


def reduce_mem_usage(df, verbose: bool = False):
    """Downcast numeric columns to reduce memory footprint.

    Useful when loading the full Home Credit dataset (~2 GB in RAM).
    """
    import pandas as pd

    start_mem = df.memory_usage().sum() / 1024**2
    for col in df.columns:
        col_type = df[col].dtype
        if pd.api.types.is_integer_dtype(col_type):
            c_min, c_max = df[col].min(), df[col].max()
            if c_min >= np.iinfo(np.int8).min and c_max <= np.iinfo(np.int8).max:
                df[col] = df[col].astype(np.int8)
            elif c_min >= np.iinfo(np.int16).min and c_max <= np.iinfo(np.int16).max:
                df[col] = df[col].astype(np.int16)
            elif c_min >= np.iinfo(np.int32).min and c_max <= np.iinfo(np.int32).max:
                df[col] = df[col].astype(np.int32)
        elif pd.api.types.is_float_dtype(col_type):
            df[col] = df[col].astype(np.float32)
    end_mem = df.memory_usage().sum() / 1024**2
    if verbose:
        get_logger().info(
            "Memory reduced from %.1f MB to %.1f MB (-%.1f%%)",
            start_mem,
            end_mem,
            100 * (start_mem - end_mem) / max(start_mem, 1e-9),
        )
    return df


__all__ = [
    "get_logger",
    "set_global_seed",
    "write_json",
    "read_json",
    "reduce_mem_usage",
]
