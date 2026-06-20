from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class StockWindowDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, feature_cols: list[str], window_size: int):
        self.feature_cols = feature_cols
        self.window_size = int(window_size)
        self.samples: list[tuple[np.ndarray, float, str, pd.Timestamp]] = []
        self._build(frame)

    def _build(self, frame: pd.DataFrame) -> None:
        for code, group in frame.groupby("ts_code", sort=False):
            group = group.sort_values("trade_date")
            features = group[self.feature_cols].to_numpy(dtype=np.float32)
            labels = group["label"].to_numpy(dtype=np.float32)
            dates = group["trade_date"].to_numpy()
            for end in range(self.window_size - 1, len(group)):
                start = end - self.window_size + 1
                window = features[start : end + 1]
                if np.isnan(window).any() or np.isnan(labels[end]):
                    continue
                self.samples.append((window, float(labels[end]), str(code), pd.Timestamp(dates[end])))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        x, y, code, date = self.samples[idx]
        return {
            "x": torch.from_numpy(x),
            "y": torch.tensor(y, dtype=torch.float32),
            "ts_code": code,
            "trade_date": date.strftime("%Y-%m-%d"),
        }


def split_by_date(frame: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_cfg = config["data"]
    train_end = pd.Timestamp(data_cfg["train_end_date"])
    valid_start = pd.Timestamp(data_cfg["valid_start_date"])
    valid_end = pd.Timestamp(data_cfg["valid_end_date"]) if data_cfg.get("valid_end_date") else None

    train = frame.loc[frame["trade_date"] <= train_end].copy()
    valid_mask = frame["trade_date"] >= valid_start
    if valid_end is not None:
        valid_mask &= frame["trade_date"] <= valid_end
    valid = frame.loc[valid_mask].copy()
    return train, valid


def latest_windows(frame: pd.DataFrame, feature_cols: list[str], window_size: int) -> pd.DataFrame:
    rows = []
    for code, group in frame.groupby("ts_code", sort=False):
        group = group.sort_values("trade_date")
        if len(group) < window_size:
            continue
        window = group.tail(window_size)
        values = window[feature_cols].to_numpy(dtype=np.float32)
        if np.isnan(values).any():
            continue
        rows.append(
            {
                "ts_code": code,
                "trade_date": window["trade_date"].iloc[-1],
                "x": values,
            }
        )
    return pd.DataFrame(rows)

