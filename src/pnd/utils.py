"""Small shared helpers."""
from __future__ import annotations

import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger(name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def save_table(df: pd.DataFrame, name: str, subdir: str = "") -> Path:
    from .config import RESULTS_TABLES
    out = RESULTS_TABLES / subdir
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.csv"
    df.to_csv(path, index=False)
    return path