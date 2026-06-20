from __future__ import annotations

import numpy as np
import pandas as pd


def daily_ic(scores: pd.DataFrame, score_col: str = "score", label_col: str = "label") -> pd.Series:
    values = {}
    for date, group in scores.groupby("trade_date"):
        if group[score_col].nunique() <= 1 or group[label_col].nunique() <= 1:
            continue
        values[date] = group[score_col].corr(group[label_col], method="spearman")
    return pd.Series(values, name="ic").dropna()


def ic_summary(scores: pd.DataFrame) -> dict[str, float]:
    ic = daily_ic(scores)
    if ic.empty:
        return {"ic_mean": np.nan, "ic_std": np.nan, "icir": np.nan}
    std = ic.std(ddof=1)
    return {
        "ic_mean": float(ic.mean()),
        "ic_std": float(std),
        "icir": float(ic.mean() / std) if std and not np.isnan(std) else np.nan,
    }


def direction_accuracy(scores: pd.DataFrame) -> float:
    pred = np.sign(scores["score"].to_numpy())
    label = np.sign(scores["label"].to_numpy())
    valid = label != 0
    if not valid.any():
        return float("nan")
    return float((pred[valid] == label[valid]).mean())


def portfolio_stats(equity: pd.DataFrame) -> dict[str, float]:
    if equity.empty or len(equity) < 2:
        return {"annual_return": np.nan, "sharpe": np.nan, "max_drawdown": np.nan}
    curve = equity["equity"].astype(float)
    daily_ret = curve.pct_change().dropna()
    total_return = curve.iloc[-1] / curve.iloc[0] - 1
    annual_return = (1 + total_return) ** (252 / max(len(daily_ret), 1)) - 1
    sharpe = np.sqrt(252) * daily_ret.mean() / daily_ret.std(ddof=1) if daily_ret.std(ddof=1) else np.nan
    drawdown = curve / curve.cummax() - 1
    return {
        "annual_return": float(annual_return),
        "sharpe": float(sharpe),
        "max_drawdown": float(drawdown.min()),
    }

