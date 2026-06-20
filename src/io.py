from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import resolve_path
from .utils import normalize_date_column, require_columns


SUPPORTED_SUFFIXES = {".csv", ".parquet", ".pq"}


def _read_one(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported data file: {path}")


def read_table(path: str | Path) -> pd.DataFrame:
    path = resolve_path(path)
    if path.is_file():
        return _read_one(path)
    if path.is_dir():
        files = sorted(p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES)
        if not files:
            raise FileNotFoundError(f"No CSV/Parquet files found under {path}")
        return pd.concat((_read_one(p) for p in files), ignore_index=True)
    raise FileNotFoundError(f"Data path does not exist: {path}")


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    rename = {col: col.lower() for col in df.columns}
    return df.rename(columns=rename)


def load_price_data(config: dict) -> pd.DataFrame:
    data_cfg = config["data"]
    date_col = data_cfg["date_column"]
    code_col = data_cfg["code_column"]
    df = standardize_columns(read_table(data_cfg["price_path"]))
    date_col = date_col.lower()
    code_col = code_col.lower()
    require_columns(df, [date_col, code_col, "open", "high", "low", "close"], "price data")
    df = normalize_date_column(df, date_col)
    df = df.rename(columns={date_col: "trade_date", code_col: "ts_code"})
    df["ts_code"] = df["ts_code"].astype(str)
    df = df.drop_duplicates(["ts_code", "trade_date"]).sort_values(["ts_code", "trade_date"])
    return df.reset_index(drop=True)


def load_optional_tables(config: dict) -> list[pd.DataFrame]:
    tables: list[pd.DataFrame] = []
    for path in config["data"].get("optional_paths", []) or []:
        table = standardize_columns(read_table(path))
        if "trade_date" in table.columns:
            table = normalize_date_column(table, "trade_date")
        if "ts_code" in table.columns:
            table["ts_code"] = table["ts_code"].astype(str)
        tables.append(table)
    return tables


def merge_optional_tables(price_df: pd.DataFrame, tables: list[pd.DataFrame]) -> pd.DataFrame:
    df = price_df.copy()
    for i, table in enumerate(tables):
        if {"ts_code", "trade_date"}.issubset(table.columns):
            suffix = f"_aux{i}"
            df = df.merge(table, on=["ts_code", "trade_date"], how="left", suffixes=("", suffix))
    return df

