from __future__ import annotations

import random

import numpy as np
import pandas as pd

from .ops import corr, cs_rank, delta, mean, ref, safe_div, std


BASE_COLUMNS = ["close", "open", "high", "low", "vol", "amount", "vwap", "turnover_rate", "net_mf_amount"]
WINDOWS = [3, 5, 10, 20, 60]


def _available(columns: list[str]) -> list[str]:
    return [col for col in BASE_COLUMNS if col in columns]


def make_random_factor(df: pd.DataFrame, rng: random.Random, idx: int) -> tuple[str, pd.Series, str]:
    cols = _available(list(df.columns))
    op = rng.choice(["ratio_mean", "delta", "std_norm", "rank_ratio", "momentum_mean"])
    n = rng.choice(WINDOWS)
    c1 = rng.choice(cols)
    c2 = rng.choice(cols)

    if op == "ratio_mean":
        values = safe_div(df[c1], mean(df, c1, n)) - 1
        expr = f"{c1}/Mean({c1},{n})-1"
    elif op == "delta":
        values = safe_div(delta(df, c1, n), ref(df, c1, n))
        expr = f"Delta({c1},{n})/Ref({c1},{n})"
    elif op == "std_norm":
        values = safe_div(std(df, c1, n), mean(df, c1, n))
        expr = f"Std({c1},{n})/Mean({c1},{n})"
    elif op == "rank_ratio":
        values = cs_rank(df, safe_div(df[c1], df[c2]))
        expr = f"Rank({c1}/{c2})"
    else:
        values = mean(df, c1, n) / mean(df, c2, n).replace(0, np.nan) - 1
        expr = f"Mean({c1},{n})/Mean({c2},{n})-1"

    name = f"rand_{idx:04d}_{op}_{c1}_{c2}_{n}"
    return name, values.replace([np.inf, -np.inf], np.nan), expr


def mine_random_factors(df: pd.DataFrame, candidates: int, seed: int) -> tuple[pd.DataFrame, list[dict]]:
    rng = random.Random(seed)
    out = df.copy()
    meta = []
    for idx in range(candidates):
        name, values, expr = make_random_factor(out, rng, idx)
        out[name] = values
        meta.append({"factor": name, "expression": expr})
    return out, meta
