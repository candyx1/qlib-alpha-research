from __future__ import annotations

import pandas as pd

from .utils import date_mask


def filter_universe(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    data_cfg = config["data"]
    df = df.copy()
    mask = date_mask(df["trade_date"], data_cfg.get("start_date"), data_cfg.get("end_date"))
    df = df.loc[mask]

    if data_cfg.get("exclude_bj", True):
        # Beijing Stock Exchange tickers normally start with 8/4 or use .BJ suffix.
        is_bj = df["ts_code"].str.endswith(".BJ") | df["ts_code"].str.match(r"^[48]")
        df = df.loc[~is_bj]

    if data_cfg.get("exclude_st", True):
        name_cols = [col for col in ["name", "stock_name", "sec_name"] if col in df.columns]
        for col in name_cols:
            name = df[col].astype(str).str.upper()
            df = df.loc[~name.str.contains("ST", regex=False)]

    return df.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)

