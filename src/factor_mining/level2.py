from __future__ import annotations

import numpy as np
import pandas as pd

from .ops import corr, cs_rank, cs_zscore, delta, mean, ref, safe_div, std


def add_level2_factors(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.sort_values(["ts_code", "trade_date"]).copy()
    factors: list[str] = []

    specs = []
    for n in [1, 3, 5, 10, 20]:
        name = f"ret_{n}"
        df[name] = safe_div(df["close"], ref(df, "close", n)) - 1
        specs.append(name)

    for n in [5, 10, 20, 60]:
        df[f"ma_{n}_bias"] = safe_div(df["close"], mean(df, "close", n)) - 1
        df[f"volatility_{n}"] = std(df, "close", n) / mean(df, "close", n)
        df[f"volume_ma_{n}_bias"] = safe_div(df["vol"], mean(df, "vol", n)) - 1
        specs += [f"ma_{n}_bias", f"volatility_{n}", f"volume_ma_{n}_bias"]

    # Rolling correlations are useful but relatively expensive on the full A-share panel.
    # Keep them out of the default fast mining path; add them manually for deeper experiments.

    df["intraday_strength"] = safe_div(df["close"] - df["open"], df["high"] - df["low"])
    df["vwap_bias"] = safe_div(df["close"], df["vwap"]) - 1 if "vwap" in df else np.nan
    df["amplitude"] = safe_div(df["high"], df["low"]) - 1
    specs += ["intraday_strength", "vwap_bias", "amplitude"]

    if "net_mf_amount" in df.columns:
        df["net_mf_amount_ratio"] = safe_div(df["net_mf_amount"], df["amount"])
        df["net_mf_amount_delta5"] = delta(df, "net_mf_amount", 5)
        specs += ["net_mf_amount_ratio", "net_mf_amount_delta5"]

    for col in ["turnover_rate", "volume_ratio", "pe_ttm", "pb", "ps_ttm", "total_mv", "circ_mv"]:
        if col in df.columns:
            df[f"{col}_rank"] = cs_rank(df, df[col])
            df[f"{col}_z"] = cs_zscore(df, df[col])
            specs += [f"{col}_rank", f"{col}_z"]

    for col in specs:
        if col in df.columns:
            df[f"{col}_rank"] = cs_rank(df, df[col])
            factors.append(col)
            factors.append(f"{col}_rank")

    df = df.replace([np.inf, -np.inf], np.nan)
    return df, factors
