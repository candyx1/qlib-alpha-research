from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.qlib_models.portfolio_model import MarketState, robust_zscore


def ts_code_to_qlib_symbol(ts_code: str) -> str:
    code, exchange = str(ts_code).split(".")
    return f"{exchange.upper()}{code}"


def load_industry_map(path: str | Path = "data/basic.csv") -> dict[str, str]:
    basic = pd.read_csv(path)
    if "ts_code" not in basic.columns or "industry" not in basic.columns:
        raise ValueError(f"{path} must contain ts_code and industry columns.")
    basic = basic.dropna(subset=["ts_code", "industry"])
    return {
        ts_code_to_qlib_symbol(row.ts_code): str(row.industry)
        for row in basic[["ts_code", "industry"]].itertuples(index=False)
    }


@dataclass(frozen=True)
class SectorSelectorConfig:
    enabled: bool = False
    sector_map_path: str = "data/basic.csv"
    top_sectors: int = 5
    min_sector_size: int = 20
    min_keep_stocks: int = 80
    max_keep_stocks: int = 300
    momentum_5_weight: float = 0.15
    momentum_20_weight: float = 0.20
    score_weight: float = 0.35
    top_score_weight: float = 0.10
    volatility_weight: float = 0.35
    breadth_weight: float = 0.10
    liquidity_weight: float = 0.05
    downside_penalty: float = 0.10
    extreme_vol_penalty: float = 0.08
    vol_target: float = 0.020


@dataclass
class SectorSelection:
    selected_sectors: list[str]
    selected_stocks: list[str]
    sector_scores: pd.DataFrame


class SectorSelector:
    """Layer-1 sector timing and Layer-2 universe filtering.

    The selector rewards sectors with strong model scores, momentum, liquidity,
    breadth, and enough volatility. Volatility is deliberately a positive term:
    the project is seeking excess return, so dead-low-vol sectors are less
    interesting. Extreme volatility and downside are still penalized.
    """

    def __init__(self, config: SectorSelectorConfig):
        self.config = config
        self.instrument_to_sector = load_industry_map(config.sector_map_path)
        self.last_selection: SectorSelection | None = None

    def _sector_series(self, instruments: pd.Index) -> pd.Series:
        return pd.Series(
            {instrument: self.instrument_to_sector.get(str(instrument), "UNKNOWN") for instrument in instruments},
            dtype="object",
        )

    @staticmethod
    def _safe_last_return(returns: pd.DataFrame) -> pd.Series:
        if returns.empty:
            return pd.Series(dtype=float)
        latest = returns.tail(1)
        if latest.empty:
            return pd.Series(dtype=float)
        return latest.iloc[0].replace([np.inf, -np.inf], np.nan)

    def score_sectors(self, state: MarketState) -> pd.DataFrame:
        score = state.score.replace([np.inf, -np.inf], np.nan).dropna()
        if score.empty:
            return pd.DataFrame()

        sectors = self._sector_series(score.index)
        returns = state.history_returns.reindex(columns=score.index).replace([np.inf, -np.inf], np.nan)
        liquidity = state.liquidity.reindex(score.index).replace([np.inf, -np.inf], np.nan)
        latest_ret = self._safe_last_return(returns).reindex(score.index)

        rows = []
        for sector, members in sectors.groupby(sectors).groups.items():
            names = list(members)
            if sector == "UNKNOWN" or len(names) < self.config.min_sector_size:
                continue
            sec_returns = returns.reindex(columns=names)
            sec_daily = sec_returns.mean(axis=1).dropna()
            if sec_daily.empty:
                continue
            score_sec = score.reindex(names).dropna()
            liq_sec = liquidity.reindex(names).dropna()
            last_sec = latest_ret.reindex(names).dropna()
            rows.append(
                {
                    "sector": sector,
                    "n": len(names),
                    "score_mean": float(score_sec.mean()) if not score_sec.empty else 0.0,
                    "score_top_mean": float(score_sec.sort_values(ascending=False).head(20).mean())
                    if not score_sec.empty
                    else 0.0,
                    "momentum_5": float((1.0 + sec_daily.tail(5)).prod() - 1.0),
                    "momentum_20": float((1.0 + sec_daily.tail(20)).prod() - 1.0),
                    "volatility_20": float(sec_daily.tail(20).std(ddof=0)) if len(sec_daily.tail(20)) > 1 else 0.0,
                    "downside_20": float((-sec_daily.tail(20).clip(upper=0.0)).mean()),
                    "breadth": float((last_sec > 0).mean()) if not last_sec.empty else 0.0,
                    "liquidity": float(np.log1p(liq_sec.clip(lower=0.0)).mean()) if not liq_sec.empty else 0.0,
                }
            )

        frame = pd.DataFrame(rows)
        if frame.empty:
            return frame
        frame = frame.set_index("sector")

        vol = frame["volatility_20"].fillna(0.0)
        vol_enough = np.tanh(vol / max(self.config.vol_target, 1e-8))
        vol_extreme = (robust_zscore(vol).clip(lower=0.0) ** 2).clip(upper=6.0)
        score = (
            self.config.score_weight * robust_zscore(frame["score_mean"])
            + self.config.top_score_weight * robust_zscore(frame["score_top_mean"])
            + self.config.momentum_5_weight * robust_zscore(frame["momentum_5"])
            + self.config.momentum_20_weight * robust_zscore(frame["momentum_20"])
            + self.config.volatility_weight * vol_enough
            + self.config.breadth_weight * robust_zscore(frame["breadth"])
            + self.config.liquidity_weight * robust_zscore(frame["liquidity"])
            - self.config.downside_penalty * robust_zscore(frame["downside_20"]).clip(lower=0.0)
            - self.config.extreme_vol_penalty * vol_extreme
        )
        frame["sector_score"] = score.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return frame.sort_values("sector_score", ascending=False)

    def select(self, state: MarketState) -> SectorSelection:
        sector_scores = self.score_sectors(state)
        if sector_scores.empty:
            stocks = list(state.score.sort_values(ascending=False).head(self.config.max_keep_stocks).index)
            selection = SectorSelection([], stocks, sector_scores)
            self.last_selection = selection
            return selection

        selected_sectors = list(sector_scores.head(self.config.top_sectors).index)
        sectors = self._sector_series(state.score.index)
        selected_stocks = [
            stock
            for stock in state.score.sort_values(ascending=False).index
            if sectors.get(stock) in selected_sectors
        ]
        if len(selected_stocks) < self.config.min_keep_stocks:
            fallback = [
                stock
                for stock in state.score.sort_values(ascending=False).index
                if stock not in selected_stocks
            ]
            selected_stocks.extend(fallback[: self.config.min_keep_stocks - len(selected_stocks)])
        selected_stocks = selected_stocks[: self.config.max_keep_stocks]
        selection = SectorSelection(selected_sectors, selected_stocks, sector_scores)
        self.last_selection = selection
        return selection

    def filter_state(self, state: MarketState) -> MarketState:
        selection = self.select(state)
        stocks = pd.Index(selection.selected_stocks)
        return MarketState(
            score=state.score.reindex(stocks).dropna(),
            history_returns=state.history_returns.reindex(columns=stocks),
            exposures=state.exposures.reindex(stocks),
            liquidity=state.liquidity.reindex(stocks),
            tradable=state.tradable.reindex(stocks).fillna(False),
            current_weight=state.current_weight,
        )
