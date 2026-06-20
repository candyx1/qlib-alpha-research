from __future__ import annotations

import numpy as np
import pandas as pd


BASE_NUMERIC_COLUMNS = ["open", "high", "low", "close", "vol", "amount"]


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window, min_periods=window).mean()
    avg_loss = loss.rolling(window, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _add_group_features(group: pd.DataFrame) -> pd.DataFrame:
    group = group.sort_values("trade_date").copy()
    close = group["close"].astype(float)
    group["ret_1"] = close.pct_change()
    group["ret_5"] = close.pct_change(5)
    group["ret_10"] = close.pct_change(10)
    group["volume_change"] = group.get("vol", pd.Series(index=group.index, dtype=float)).pct_change()
    group["amount_change"] = group.get("amount", pd.Series(index=group.index, dtype=float)).pct_change()

    for window in [5, 10, 20]:
        ma = close.rolling(window, min_periods=window).mean()
        group[f"ma_{window}_ratio"] = close / ma - 1

    group["volatility_10"] = group["ret_1"].rolling(10, min_periods=10).std()
    group["volatility_20"] = group["ret_1"].rolling(20, min_periods=20).std()
    group["rsi_14"] = _rsi(close, 14)

    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    group["macd"] = ema12 - ema26
    group["macd_signal"] = group["macd"].ewm(span=9, adjust=False, min_periods=9).mean()
    group["macd_hist"] = group["macd"] - group["macd_signal"]
    return group


def add_labels(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    df = df.sort_values(["ts_code", "trade_date"]).copy()
    future_close = df.groupby("ts_code")["close"].shift(-horizon)
    df["label"] = future_close / df["close"] - 1
    return df


def cross_sectional_zscore(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    grouped = df.groupby("trade_date", sort=False)
    means = grouped[feature_cols].transform("mean")
    stds = grouped[feature_cols].transform("std").replace(0, np.nan)
    df[feature_cols] = (df[feature_cols] - means) / stds
    return df


def build_features(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, list[str]]:
    feature_cfg = config["features"]
    df = df.copy()
    df["raw_close"] = df["close"]
    df = df.groupby("ts_code", group_keys=False).apply(_add_group_features)
    df = add_labels(df, int(feature_cfg.get("label_horizon", 1)))

    requested = feature_cfg.get("columns") or []
    feature_cols = [col for col in requested if col in df.columns]
    missing = [col for col in requested if col not in df.columns]
    if missing:
        raise ValueError(f"Configured feature columns are missing: {missing}")

    if feature_cfg.get("cross_sectional_zscore", True):
        feature_cols = [col for col in feature_cols if pd.api.types.is_numeric_dtype(df[col])]
        df = cross_sectional_zscore(df, feature_cols)

    keep_cols = ["ts_code", "trade_date", "label", "raw_close"] + feature_cols
    for col in ["open", "high", "low", "vol", "amount"]:
        if col in df.columns and col not in keep_cols:
            keep_cols.append(col)

    df = df[keep_cols].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=feature_cols + ["label"]).sort_values(["ts_code", "trade_date"])
    return df.reset_index(drop=True), feature_cols
