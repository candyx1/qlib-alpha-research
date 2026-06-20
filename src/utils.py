from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def normalize_date_column(df: pd.DataFrame, column: str = "trade_date") -> pd.DataFrame:
    df = df.copy()
    raw = df[column].astype(str)
    if raw.str.fullmatch(r"\d{8}").all():
        df[column] = pd.to_datetime(raw, format="%Y%m%d")
    else:
        df[column] = pd.to_datetime(raw)
    return df


def date_mask(
    dates: pd.Series,
    start: str | None = None,
    end: str | None = None,
) -> pd.Series:
    mask = pd.Series(True, index=dates.index)
    if start:
        mask &= dates >= pd.Timestamp(start)
    if end:
        mask &= dates <= pd.Timestamp(end)
    return mask


def require_columns(df: pd.DataFrame, columns: Iterable[str], table_name: str) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"{table_name} is missing required columns: {missing}")

