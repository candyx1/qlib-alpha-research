from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import resolve_path
from .utils import ensure_dir, normalize_date_column


def qlib_symbol(ts_code: str) -> str:
    code = str(ts_code)
    if code.endswith(".SZ"):
        return "SZ" + code[:6]
    if code.endswith(".SH"):
        return "SH" + code[:6]
    if code.endswith(".BJ"):
        return "BJ" + code[:6]
    return code


def tushare_symbol(symbol: str) -> str:
    symbol = str(symbol)
    if symbol.startswith("SZ"):
        return symbol[2:] + ".SZ"
    if symbol.startswith("SH"):
        return symbol[2:] + ".SH"
    if symbol.startswith("BJ"):
        return symbol[2:] + ".BJ"
    return symbol


def list_daily_files(root: str | Path, start: str | None = None, end: str | None = None) -> list[Path]:
    root = resolve_path(root)
    start_ts = pd.Timestamp(start) if start else None
    end_ts = pd.Timestamp(end) if end else None
    files = []
    for path in sorted(root.glob("*.csv")):
        try:
            date = pd.Timestamp(path.stem)
        except ValueError:
            continue
        if start_ts is not None and date < start_ts:
            continue
        if end_ts is not None and date > end_ts:
            continue
        files.append(path)
    return files


def _read_dated_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "trade_date" in df.columns:
        df = normalize_date_column(df, "trade_date")
    return df


def load_basic(root: str | Path = "data") -> pd.DataFrame:
    path = resolve_path(root) / "basic.csv"
    basic = pd.read_csv(path)
    basic["ts_code"] = basic["ts_code"].astype(str)
    return basic


def daily_st_codes(root: str | Path, date: pd.Timestamp) -> set[str]:
    path = resolve_path(root) / "stock_st" / f"{date:%Y%m%d}.csv"
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    if "ts_code" not in df.columns:
        return set()
    return set(df["ts_code"].astype(str))


def static_universe(root: str | Path = "data", exclude_bj: bool = True, exclude_st_names: bool = True) -> set[str]:
    basic = load_basic(root)
    mask = pd.Series(True, index=basic.index)
    if exclude_bj and "market" in basic.columns:
        market = basic["market"].astype(str)
        mask &= ~market.str.contains("北|BJ|北交", case=False, regex=True)
    if exclude_bj:
        mask &= ~basic["ts_code"].str.endswith(".BJ")
        mask &= ~basic["ts_code"].str.match(r"^[48]")
    if exclude_st_names and "name" in basic.columns:
        mask &= ~basic["name"].astype(str).str.upper().str.contains("ST", regex=False)
    return set(basic.loc[mask, "ts_code"].astype(str))


def load_panel(
    root: str | Path = "data",
    start: str | None = None,
    end: str | None = None,
    include_metric: bool = True,
    include_moneyflow: bool = True,
    dynamic_st: bool = True,
    exclude_bj: bool = True,
    exclude_static_st: bool = True,
) -> pd.DataFrame:
    root = resolve_path(root)
    allowed = static_universe(root, exclude_bj=exclude_bj, exclude_st_names=exclude_static_st)
    frames = []
    for daily_path in list_daily_files(root / "daily", start=start, end=end):
        date = pd.Timestamp(daily_path.stem)
        day = _read_dated_csv(daily_path)
        day["ts_code"] = day["ts_code"].astype(str)
        day = day.loc[day["ts_code"].isin(allowed)]
        if dynamic_st:
            st_codes = daily_st_codes(root, date)
            if st_codes:
                day = day.loc[~day["ts_code"].isin(st_codes)]

        if include_metric:
            metric_path = root / "metric" / daily_path.name
            if metric_path.exists():
                metric = _read_dated_csv(metric_path).drop(columns=["close"], errors="ignore")
                metric["ts_code"] = metric["ts_code"].astype(str)
                day = day.merge(metric, on=["ts_code", "trade_date"], how="left")

        if include_moneyflow:
            money_path = root / "moneyflow" / daily_path.name
            if money_path.exists():
                money = _read_dated_csv(money_path)
                money["ts_code"] = money["ts_code"].astype(str)
                day = day.merge(money, on=["ts_code", "trade_date"], how="left")
        frames.append(day)

    if not frames:
        raise FileNotFoundError(f"No daily files found under {root / 'daily'} for {start} - {end}")
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    return panel


def export_symbol_csv(panel: pd.DataFrame, output_dir: str | Path) -> Path:
    output_dir = ensure_dir(resolve_path(output_dir))
    qlib = panel.copy()
    qlib["symbol"] = qlib["ts_code"].map(qlib_symbol)
    qlib = qlib.rename(columns={"trade_date": "date", "vol": "volume", "amount": "money"})
    qlib["factor"] = 1.0
    qlib = qlib.sort_values(["symbol", "date"])
    for symbol, group in qlib.groupby("symbol", sort=False):
        group = group.drop(columns=["ts_code"])
        group.to_csv(output_dir / f"{symbol}.csv", index=False)
    return output_dir


def export_market_csv(root: str | Path, output_dir: str | Path) -> None:
    root = resolve_path(root)
    output_dir = ensure_dir(resolve_path(output_dir))
    market_dir = root / "market"
    if not market_dir.exists():
        return
    for path in sorted(market_dir.glob("*.csv")):
        df = pd.read_csv(path)
        if "trade_date" in df.columns:
            df = normalize_date_column(df, "trade_date")
        df = df.rename(columns={"trade_date": "date", "vol": "volume", "amount": "money"})
        df["symbol"] = qlib_symbol(path.stem)
        df["factor"] = 1.0
        df.to_csv(output_dir / f"{qlib_symbol(path.stem)}.csv", index=False)
