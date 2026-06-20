from __future__ import annotations

import numpy as np
import pandas as pd


def add_forward_label(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    out = df.sort_values(["ts_code", "trade_date"]).copy()
    out["label"] = out.groupby("ts_code")["close"].shift(-horizon) / out["close"] - 1
    return out


def by_stock(df: pd.DataFrame, col: str):
    return df.groupby("ts_code", sort=False)[col]


def ref(df: pd.DataFrame, col: str, n: int) -> pd.Series:
    return by_stock(df, col).shift(n)


def delta(df: pd.DataFrame, col: str, n: int) -> pd.Series:
    return df[col] - ref(df, col, n)


def mean(df: pd.DataFrame, col: str, n: int) -> pd.Series:
    return by_stock(df, col).transform(lambda s: s.rolling(n, min_periods=n).mean())


def std(df: pd.DataFrame, col: str, n: int) -> pd.Series:
    return by_stock(df, col).transform(lambda s: s.rolling(n, min_periods=n).std())


def corr(df: pd.DataFrame, left: str, right: str, n: int) -> pd.Series:
    return df.groupby("ts_code", sort=False).apply(
        lambda g: g[left].rolling(n, min_periods=n).corr(g[right])
    ).reset_index(level=0, drop=True)


def safe_div(a: pd.Series, b: pd.Series | float) -> pd.Series:
    if isinstance(b, pd.Series):
        b = b.replace(0, np.nan)
    return a / b


def cs_rank(df: pd.DataFrame, values: pd.Series) -> pd.Series:
    tmp = pd.DataFrame({"trade_date": df["trade_date"], "value": values})
    return tmp.groupby("trade_date")["value"].rank(pct=True)


def cs_zscore(df: pd.DataFrame, values: pd.Series) -> pd.Series:
    tmp = pd.DataFrame({"trade_date": df["trade_date"], "value": values})
    grouped = tmp.groupby("trade_date")["value"]
    mu = grouped.transform("mean")
    sigma = grouped.transform("std").replace(0, np.nan)
    return (tmp["value"] - mu) / sigma


def rank_ic(frame: pd.DataFrame, factor: str, label_col: str = "label") -> pd.Series:
    values = {}
    for date, group in frame.groupby("trade_date"):
        sub = group[[factor, label_col]].dropna()
        if len(sub) < 20 or sub[factor].nunique() <= 1 or sub[label_col].nunique() <= 1:
            continue
        values[date] = sub[factor].corr(sub[label_col], method="spearman")
    return pd.Series(values, name=factor).dropna()


def factor_summary(frame: pd.DataFrame, factors: list[str]) -> pd.DataFrame:
    rows = []
    for factor in factors:
        ic = rank_ic(frame, factor)
        coverage = float(frame[factor].notna().mean())
        if ic.empty:
            rows.append({"factor": factor, "ic_mean": np.nan, "ic_std": np.nan, "icir": np.nan, "coverage": coverage})
            continue
        std_value = ic.std(ddof=1)
        rows.append(
            {
                "factor": factor,
                "ic_mean": float(ic.mean()),
                "ic_std": float(std_value),
                "icir": float(ic.mean() / std_value) if std_value else np.nan,
                "coverage": coverage,
            }
        )
    return pd.DataFrame(rows).sort_values("icir", key=lambda s: s.abs(), ascending=False)

