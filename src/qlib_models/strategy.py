from __future__ import annotations

import numpy as np
import pandas as pd

from qlib.data import D
from qlib.backtest.position import Position
from qlib.contrib.strategy.signal_strategy import WeightStrategyBase
from qlib.utils import get_pre_trading_date

from src.qlib_models.portfolio_model import (
    DEFAULT_NEUTRALIZE_EXPOSURES,
    HeuristicStrategyParameterModel,
    MarketState,
    ObjectiveConfig,
    PortfolioConstraints,
    PortfolioPolicy,
    ScoreCalibrator,
    TorchStrategyParameterModel,
    UniverseFilter,
    parse_exposure_list,
)
from src.qlib_models.sector_model import SectorSelector, SectorSelectorConfig


class TopkEqualWeightStrategy(WeightStrategyBase):
    """Pure alpha-first top-k equal-weight strategy with optional sector gate."""

    def __init__(
        self,
        *,
        topk: int,
        risk_degree: float = 0.95,
        only_tradable: bool = True,
        sector_filter: bool = False,
        sector_map_path: str = "data/basic.csv",
        top_sectors: int = 5,
        sector_min_size: int = 20,
        sector_min_keep_stocks: int = 80,
        sector_max_keep_stocks: int = 300,
        sector_score_weight: float = 0.35,
        sector_top_score_weight: float = 0.10,
        sector_momentum_5_weight: float = 0.15,
        sector_momentum_20_weight: float = 0.20,
        sector_volatility_weight: float = 0.35,
        sector_breadth_weight: float = 0.10,
        sector_liquidity_weight: float = 0.05,
        sector_downside_penalty: float = 0.10,
        sector_extreme_vol_penalty: float = 0.08,
        sector_vol_target: float = 0.020,
        **kwargs,
    ):
        kwargs.setdefault("risk_degree", 1.0)
        super().__init__(**kwargs)
        self.topk = int(topk)
        self.risk_degree = float(risk_degree)
        self.only_tradable = bool(only_tradable)
        self.sector_selector = (
            SectorSelector(
                SectorSelectorConfig(
                    enabled=True,
                    sector_map_path=sector_map_path,
                    top_sectors=int(top_sectors),
                    min_sector_size=int(sector_min_size),
                    min_keep_stocks=int(sector_min_keep_stocks),
                    max_keep_stocks=int(sector_max_keep_stocks),
                    score_weight=float(sector_score_weight),
                    top_score_weight=float(sector_top_score_weight),
                    momentum_5_weight=float(sector_momentum_5_weight),
                    momentum_20_weight=float(sector_momentum_20_weight),
                    volatility_weight=float(sector_volatility_weight),
                    breadth_weight=float(sector_breadth_weight),
                    liquidity_weight=float(sector_liquidity_weight),
                    downside_penalty=float(sector_downside_penalty),
                    extreme_vol_penalty=float(sector_extreme_vol_penalty),
                    vol_target=float(sector_vol_target),
                )
            )
            if sector_filter
            else None
        )

    def _tradable_filter(self, stocks, trade_start_time, trade_end_time):
        if not self.only_tradable:
            return list(stocks)
        return [
            stock
            for stock in stocks
            if self.trade_exchange.is_stock_tradable(
                stock_id=stock,
                start_time=trade_start_time,
                end_time=trade_end_time,
            )
        ]

    def _selector_state(self, score: pd.Series, trade_start_time, trade_end_time) -> MarketState:
        stocks = list(score.index)
        signal_time = get_pre_trading_date(pd.Timestamp(trade_start_time), future=True)
        end_time = pd.Timestamp(signal_time)
        start_time = end_time - pd.Timedelta(days=120)
        fields = ["$close", "$money", "$turnover_rate", "$volume_ratio", "$total_mv", "$circ_mv"]
        data = D.features(stocks, fields, start_time=start_time, end_time=end_time, freq="day", disk_cache=True)
        if data.empty:
            return MarketState(
                score=score,
                history_returns=pd.DataFrame(columns=stocks),
                exposures=pd.DataFrame(index=stocks),
                liquidity=pd.Series(0.0, index=stocks),
                tradable=pd.Series(True, index=stocks),
                current_weight=pd.Series(dtype=float),
            )
        close = data["$close"].unstack("instrument").reindex(columns=stocks)
        returns = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).tail(60)
        money = data["$money"].unstack("instrument").reindex(columns=stocks)
        liquidity = money.tail(20).mean().fillna(0.0)
        latest = data.groupby("instrument").tail(1).reset_index(level="datetime", drop=True)
        exposures = pd.DataFrame(index=stocks)
        exposures["price"] = latest["$close"].reindex(stocks).astype(float)
        exposures["log_mcap"] = np.log1p(latest["$total_mv"].reindex(stocks).clip(lower=0).astype(float))
        exposures["log_amount"] = np.log1p(liquidity.reindex(stocks).clip(lower=0).astype(float))
        exposures["turnover"] = latest["$turnover_rate"].reindex(stocks).astype(float)
        exposures["volume_ratio"] = latest["$volume_ratio"].reindex(stocks).astype(float)
        exposures["volatility"] = returns.std().reindex(stocks).astype(float)
        return MarketState(
            score=score,
            history_returns=returns,
            exposures=exposures,
            liquidity=liquidity,
            tradable=pd.Series(True, index=stocks),
            current_weight=pd.Series(dtype=float),
        )

    def generate_target_weight_position(self, score, current: Position, trade_start_time, trade_end_time):
        if isinstance(score, pd.DataFrame):
            score = score.iloc[:, 0]
        score = score.astype(float).replace([np.inf, -np.inf], np.nan).dropna().sort_values(ascending=False)
        tradable = self._tradable_filter(score.index, trade_start_time, trade_end_time)
        score = score.reindex(tradable).dropna().sort_values(ascending=False)
        if self.sector_selector is not None and not score.empty:
            state = self._selector_state(score, trade_start_time, trade_end_time)
            score = self.sector_selector.filter_state(state).score.sort_values(ascending=False)
        selected = list(score.head(self.topk).index)
        if not selected:
            return {}
        weight = self.risk_degree / len(selected)
        return {stock: float(weight) for stock in selected}


class PortfolioEnsembleTopkStrategy(WeightStrategyBase):
    """Portfolio-level ensemble for two independent alpha signals.

    Each signal forms its own TopK book first. The strategy then merges the two
    books and allocates capital at the holding layer, avoiding the rank dilution
    that can happen when two low-overlap signals are blended before selection.
    """

    def __init__(
        self,
        *,
        secondary_signal,
        primary_topk: int = 10,
        secondary_topk: int = 10,
        target_topk: int = 20,
        n_drop: int = 1,
        risk_degree: float = 1.0,
        primary_weight: float = 0.5,
        secondary_weight: float = 0.5,
        weight_method: str = "source_equal",
        max_weight: float | None = 0.08,
        score_clip: float = 3.0,
        only_tradable: bool = True,
        **kwargs,
    ):
        kwargs.setdefault("risk_degree", 1.0)
        super().__init__(**kwargs)
        self.secondary_signal = self._as_score_series(secondary_signal)
        self.primary_topk = int(primary_topk)
        self.secondary_topk = int(secondary_topk)
        self.target_topk = int(target_topk)
        self.n_drop = int(n_drop)
        self.risk_degree = float(risk_degree)
        total_source_weight = float(primary_weight) + float(secondary_weight)
        if total_source_weight <= 0:
            raise ValueError("primary_weight + secondary_weight must be positive.")
        self.primary_weight = float(primary_weight) / total_source_weight
        self.secondary_weight = float(secondary_weight) / total_source_weight
        self.weight_method = str(weight_method)
        self.max_weight = None if max_weight is None else float(max_weight)
        self.score_clip = float(score_clip)
        self.only_tradable = bool(only_tradable)

    @staticmethod
    def _as_score_series(signal) -> pd.Series:
        if isinstance(signal, pd.DataFrame):
            if "score" in signal.columns:
                signal = signal["score"]
            else:
                signal = signal.iloc[:, 0]
        signal = signal.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        if not isinstance(signal.index, pd.MultiIndex):
            raise ValueError("secondary_signal must use a datetime/instrument MultiIndex.")
        return signal.sort_index()

    def _tradable_filter(self, stocks, trade_start_time, trade_end_time):
        if not self.only_tradable:
            return list(stocks)
        return [
            stock
            for stock in stocks
            if self.trade_exchange.is_stock_tradable(
                stock_id=stock,
                start_time=trade_start_time,
                end_time=trade_end_time,
            )
        ]

    @staticmethod
    def _normalize_scores(scores: pd.Series, clip: float) -> pd.Series:
        scores = scores.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        if scores.empty:
            return scores
        rank = scores.rank(method="first", pct=True)
        std = rank.std(ddof=0)
        if np.isfinite(std) and std > 0:
            rank = (rank - rank.mean()) / std
        else:
            rank = rank - rank.mean()
        return rank.clip(-clip, clip)

    def _secondary_for_trade_date(self, trade_start_time) -> pd.Series:
        index = self.secondary_signal.index
        date_level = "datetime" if "datetime" in index.names else index.names[0]
        trade_date = pd.Timestamp(trade_start_time)
        candidates = [
            get_pre_trading_date(trade_date, future=True),
            trade_date,
        ]
        for date in candidates:
            try:
                score = self.secondary_signal.xs(pd.Timestamp(date), level=date_level)
            except KeyError:
                continue
            return score.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        return pd.Series(dtype=float)

    def _rank_union(self, primary: pd.Series, secondary: pd.Series) -> list[str]:
        primary_norm = self._normalize_scores(primary, self.score_clip)
        secondary_norm = self._normalize_scores(secondary, self.score_clip)
        combined_index = primary_norm.index.union(secondary_norm.index)
        combined = (
            self.primary_weight * primary_norm.reindex(combined_index).fillna(0.0)
            + self.secondary_weight * secondary_norm.reindex(combined_index).fillna(0.0)
        )
        return list(combined.sort_values(ascending=False).head(self.target_topk).index)

    def _apply_cap(self, weights: pd.Series) -> pd.Series:
        weights = weights.astype(float).clip(lower=0.0)
        if weights.sum() <= 0:
            weights[:] = 1.0 / len(weights)
        weights = weights / weights.sum() * self.risk_degree
        if self.max_weight is None or weights.empty:
            return weights

        # If the requested cap is impossible for the selected count, use the
        # tightest feasible cap and stay fully invested at risk_degree.
        cap = max(self.max_weight, self.risk_degree / len(weights))
        for _ in range(len(weights) + 1):
            over = weights > cap
            if not over.any():
                break
            excess = float((weights.loc[over] - cap).sum())
            weights.loc[over] = cap
            under = weights < cap
            if not under.any() or weights.loc[under].sum() <= 0:
                break
            room = (cap - weights.loc[under]).clip(lower=0.0)
            if room.sum() <= 0:
                break
            add = excess * room / room.sum()
            weights.loc[under] = (weights.loc[under] + add).clip(upper=cap)
        if weights.sum() > 0:
            weights = weights / weights.sum() * self.risk_degree
        return weights

    def _target_weights(self, primary: pd.Series, secondary: pd.Series, selected: list[str]) -> pd.Series:
        if not selected:
            return pd.Series(dtype=float)
        selected_index = pd.Index(selected)
        if self.weight_method == "equal":
            weights = pd.Series(1.0, index=selected_index)
        elif self.weight_method == "score":
            primary_norm = self._normalize_scores(primary, self.score_clip)
            secondary_norm = self._normalize_scores(secondary, self.score_clip)
            score = (
                self.primary_weight * primary_norm.reindex(selected_index).fillna(0.0)
                + self.secondary_weight * secondary_norm.reindex(selected_index).fillna(0.0)
            )
            weights = (score - score.min()) + 1e-6
        elif self.weight_method == "source_equal":
            weights = pd.Series(0.0, index=selected_index)
            primary_names = [stock for stock in primary.head(self.primary_topk).index if stock in selected_index]
            secondary_names = [stock for stock in secondary.head(self.secondary_topk).index if stock in selected_index]
            if primary_names:
                weights.loc[primary_names] += self.primary_weight / len(primary_names)
            if secondary_names:
                weights.loc[secondary_names] += self.secondary_weight / len(secondary_names)
            if weights.sum() <= 0:
                weights[:] = 1.0
        else:
            raise ValueError(f"Unknown ensemble weight_method: {self.weight_method}")
        return self._apply_cap(weights)

    def generate_target_weight_position(self, score, current: Position, trade_start_time, trade_end_time):
        if isinstance(score, pd.DataFrame):
            score = score.iloc[:, 0]
        primary = score.astype(float).replace([np.inf, -np.inf], np.nan).dropna().sort_values(ascending=False)
        secondary = self._secondary_for_trade_date(trade_start_time).sort_values(ascending=False)
        if primary.empty and secondary.empty:
            return {}

        names = primary.index.union(secondary.index)
        tradable = self._tradable_filter(names, trade_start_time, trade_end_time)
        primary = primary.reindex(tradable).dropna().sort_values(ascending=False)
        secondary = secondary.reindex(tradable).dropna().sort_values(ascending=False)

        primary_book = primary.head(self.primary_topk)
        secondary_book = secondary.head(self.secondary_topk)
        union_names = list(primary_book.index.union(secondary_book.index))
        ranked_union = self._rank_union(primary_book, secondary_book)
        selected = [stock for stock in ranked_union if stock in union_names]

        current_weight = current.get_stock_weight_dict(only_stock=False)
        current_names = [stock for stock, weight in current_weight.items() if weight > 0 and stock in union_names]
        if current_names:
            combined_rank = pd.Series(range(len(selected), 0, -1), index=selected, dtype=float)
            ranked_current = combined_rank.reindex(current_names).fillna(-1.0).sort_values(ascending=True)
            sell = set(ranked_current.head(max(self.n_drop, 0)).index)
            keep = [stock for stock in current_names if stock not in sell]
            need = max(self.target_topk - len(keep), 0)
            buy_pool = [stock for stock in selected if stock not in keep]
            selected = keep + buy_pool[:need]

        selected = selected[: self.target_topk]
        weights = self._target_weights(primary_book, secondary_book, selected)
        return {stock: float(weight) for stock, weight in weights.items() if weight > 0}


class TopkScoreWeightedStrategy(WeightStrategyBase):
    """Long-only top-k strategy with score-sensitive target weights.

    Qlib's TopkDropoutStrategy uses the signal mainly for ranking and then buys
    new names with equal cash allocation. This strategy converts the top-k signal
    scores into target portfolio weights, so stronger predictions receive larger
    capital allocation while caps keep the portfolio from becoming too concentrated.
    """

    def __init__(
        self,
        *,
        topk: int,
        method: str = "softmax",
        temperature: float = 1.0,
        max_weight: float | None = 0.10,
        min_weight: float = 0.0,
        score_clip: float = 3.0,
        neutralize_exposures: str | tuple[str, ...] | list[str] | None = None,
        only_tradable: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.topk = int(topk)
        self.method = method
        self.temperature = float(temperature)
        self.max_weight = None if max_weight is None else float(max_weight)
        self.min_weight = float(min_weight)
        self.score_clip = float(score_clip)
        self.neutralize_exposures = (
            tuple()
            if neutralize_exposures is None
            else parse_exposure_list(neutralize_exposures, default=DEFAULT_NEUTRALIZE_EXPOSURES)
        )
        self.score_calibrator = ScoreCalibrator(
            clip=self.score_clip,
            rank_weight=0.0,
            neutralize_exposures=self.neutralize_exposures,
        )
        self.only_tradable = bool(only_tradable)

    def _tradable_filter(self, stocks, trade_start_time, trade_end_time):
        if not self.only_tradable:
            return list(stocks)
        return [
            stock
            for stock in stocks
            if self.trade_exchange.is_stock_tradable(
                stock_id=stock,
                start_time=trade_start_time,
                end_time=trade_end_time,
            )
        ]

    def _normalize_scores(self, scores: pd.Series) -> pd.Series:
        scores = scores.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        if scores.empty:
            return scores
        std = scores.std(ddof=0)
        if np.isfinite(std) and std > 0:
            scores = (scores - scores.mean()) / std
        else:
            scores = scores - scores.mean()
        return scores.clip(-self.score_clip, self.score_clip)

    def _score_exposures(self, stocks: list[str], trade_start_time) -> pd.DataFrame:
        if not self.neutralize_exposures or not stocks:
            return pd.DataFrame(index=stocks)
        end_time = get_pre_trading_date(pd.Timestamp(trade_start_time), future=True)
        start_time = pd.Timestamp(end_time) - pd.Timedelta(days=90)
        fields = ["$close", "$money", "$turnover_rate", "$volume_ratio", "$total_mv"]
        data = D.features(
            stocks,
            fields,
            start_time=start_time,
            end_time=end_time,
            freq="day",
            disk_cache=True,
        )
        if data.empty:
            return pd.DataFrame(index=stocks)

        close = data["$close"].unstack("instrument").reindex(columns=stocks)
        returns = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
        money = data["$money"].unstack("instrument").reindex(columns=stocks)
        latest = data.groupby("instrument").tail(1).reset_index(level="datetime", drop=True)

        exposures = pd.DataFrame(index=stocks)
        exposures["price"] = latest["$close"].reindex(stocks).astype(float)
        exposures["log_mcap"] = np.log1p(latest["$total_mv"].reindex(stocks).clip(lower=0).astype(float))
        exposures["log_amount"] = np.log1p(money.tail(20).mean().reindex(stocks).clip(lower=0).astype(float))
        exposures["turnover"] = latest["$turnover_rate"].reindex(stocks).astype(float)
        exposures["volume_ratio"] = latest["$volume_ratio"].reindex(stocks).astype(float)
        exposures["volatility"] = returns.tail(60).std().reindex(stocks).astype(float)
        return exposures

    def _neutralized_scores(self, scores: pd.Series, trade_start_time) -> pd.Series:
        scores = scores.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        if scores.empty or not self.neutralize_exposures:
            return scores
        exposures = self._score_exposures(list(scores.index), trade_start_time)
        neutralized = self.score_calibrator.neutralize(self._normalize_scores(scores), exposures.reindex(scores.index))
        return self._normalize_scores(neutralized).sort_values(ascending=False)

    def _score_to_weight(self, scores: pd.Series) -> pd.Series:
        if scores.empty:
            return scores

        if self.method == "softmax":
            temp = max(self.temperature, 1e-6)
            values = np.exp((scores / temp) - (scores / temp).max())
            weights = pd.Series(values, index=scores.index)
        elif self.method == "rank":
            weights = scores.rank(method="first", ascending=True)
        elif self.method == "positive":
            weights = scores - scores.min()
            weights = weights + 1e-6
        else:
            raise ValueError(f"Unknown weighting method: {self.method}")

        weights = weights / weights.sum()
        if self.min_weight > 0:
            weights = weights.clip(lower=self.min_weight)
            weights = weights / weights.sum()
        if self.max_weight is not None:
            weights = self._apply_weight_cap(weights, self.max_weight)
        return weights / weights.sum()

    @staticmethod
    def _apply_weight_cap(weights: pd.Series, cap: float) -> pd.Series:
        if cap <= 0:
            raise ValueError("max_weight must be positive.")
        weights = weights.copy()
        for _ in range(len(weights) + 1):
            over = weights > cap
            if not over.any():
                break
            excess = float((weights.loc[over] - cap).sum())
            weights.loc[over] = cap
            under = ~over
            if not under.any() or weights.loc[under].sum() <= 0:
                break
            weights.loc[under] += excess * weights.loc[under] / weights.loc[under].sum()
        return weights

    def generate_target_weight_position(
        self,
        score,
        current: Position,
        trade_start_time,
        trade_end_time,
    ):
        if isinstance(score, pd.DataFrame):
            score = score.iloc[:, 0]
        score = score.replace([np.inf, -np.inf], np.nan).dropna().sort_values(ascending=False)
        candidates = self._tradable_filter(score.index, trade_start_time, trade_end_time)
        score = self._neutralized_scores(score.reindex(candidates), trade_start_time)
        selected = score.head(self.topk).index.tolist()
        if not selected:
            return {}

        selected_scores = self._normalize_scores(score.reindex(selected))
        weights = self._score_to_weight(selected_scores)
        return {stock: float(weight) for stock, weight in weights.items() if weight > 0}


class WCVARStrategy(TopkScoreWeightedStrategy):
    """Top-k score strategy with a weighted CVaR portfolio construction step.

    The strategy first keeps the strongest ``candidate_pool`` names by model
    score. It then estimates recent return scenarios from Qlib close prices and
    searches for long-only weights that trade off predicted score, CVaR, turnover,
    and concentration. It is intentionally dependency-light, so it can run in the
    same remote qrun environment without scipy/cvxpy.
    """

    def __init__(
        self,
        *,
        topk: int,
        candidate_pool: int | None = None,
        risk_window: int = 60,
        cvar_alpha: float = 0.95,
        risk_aversion: float = 4.0,
        turnover_penalty: float = 0.10,
        concentration_penalty: float = 0.02,
        max_weight: float | None = 0.10,
        min_weight: float = 0.0,
        score_clip: float = 3.0,
        search_rounds: int = 400,
        step_size: float = 0.03,
        random_seed: int = 42,
        **kwargs,
    ):
        super().__init__(
            topk=topk,
            method="softmax",
            temperature=1.0,
            max_weight=max_weight,
            min_weight=min_weight,
            score_clip=score_clip,
            **kwargs,
        )
        self.candidate_pool = int(candidate_pool) if candidate_pool is not None else max(int(topk) * 3, int(topk))
        self.risk_window = int(risk_window)
        self.cvar_alpha = float(cvar_alpha)
        self.risk_aversion = float(risk_aversion)
        self.turnover_penalty = float(turnover_penalty)
        self.concentration_penalty = float(concentration_penalty)
        self.search_rounds = int(search_rounds)
        self.step_size = float(step_size)
        self.random_seed = int(random_seed)

    def _history_returns(self, stocks: list[str], trade_start_time) -> pd.DataFrame:
        if not stocks:
            return pd.DataFrame()
        end_time = get_pre_trading_date(pd.Timestamp(trade_start_time), future=True)
        start_time = pd.Timestamp(end_time) - pd.Timedelta(days=max(self.risk_window * 3, 90))
        close = D.features(
            stocks,
            ["$close"],
            start_time=start_time,
            end_time=end_time,
            freq="day",
            disk_cache=True,
        )
        if close.empty:
            return pd.DataFrame()
        close = close["$close"].unstack("instrument").reindex(columns=stocks)
        returns = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
        returns = returns.tail(self.risk_window).dropna(how="all")
        return returns.fillna(0.0)

    def _current_weights(self, current: Position, stocks: list[str]) -> pd.Series:
        current_weight = current.get_stock_weight_dict(only_stock=False)
        return pd.Series({stock: float(current_weight.get(stock, 0.0)) for stock in stocks}, index=stocks)

    def _repair_weights(self, weights: pd.Series) -> pd.Series:
        weights = weights.astype(float).clip(lower=0.0)
        if self.min_weight > 0:
            active = weights > 0
            weights.loc[active] = weights.loc[active].clip(lower=self.min_weight)
        if weights.sum() <= 0:
            weights[:] = 1.0 / len(weights)
        weights = weights / weights.sum()
        if self.max_weight is not None:
            weights = self._apply_weight_cap(weights, self.max_weight)
        if self.min_weight > 0:
            active = weights > 0
            floor_total = self.min_weight * int(active.sum())
            if floor_total < 1.0 and active.any():
                excess = (weights.loc[active] - self.min_weight).clip(lower=0)
                if excess.sum() > 0:
                    weights.loc[active] = self.min_weight + excess / excess.sum() * (1.0 - floor_total)
        return weights / weights.sum()

    def _cvar(self, returns: pd.DataFrame, weights: pd.Series) -> float:
        if returns.empty:
            return 0.0
        aligned = returns.reindex(columns=weights.index).fillna(0.0)
        portfolio_returns = aligned.to_numpy(dtype=float) @ weights.to_numpy(dtype=float)
        losses = -portfolio_returns
        var = np.quantile(losses, self.cvar_alpha)
        tail = losses[losses >= var]
        return float(tail.mean()) if len(tail) else float(var)

    def _objective(
        self,
        weights: pd.Series,
        scores: pd.Series,
        returns: pd.DataFrame,
        current_weights: pd.Series,
    ) -> float:
        expected_score = float((scores.reindex(weights.index).fillna(0.0) * weights).sum())
        cvar = self._cvar(returns, weights)
        turnover = float((weights - current_weights.reindex(weights.index).fillna(0.0)).abs().sum())
        concentration = float((weights**2).sum())
        return expected_score - self.risk_aversion * cvar - self.turnover_penalty * turnover - self.concentration_penalty * concentration

    def _optimize_weights(
        self,
        scores: pd.Series,
        returns: pd.DataFrame,
        current_weights: pd.Series,
        trade_start_time,
    ) -> pd.Series:
        scores = self._normalize_scores(scores)
        if scores.empty:
            return scores
        initial = self._score_to_weight(scores)
        best = self._repair_weights(initial)
        best_value = self._objective(best, scores, returns, current_weights)

        seed = self.random_seed + int(pd.Timestamp(trade_start_time).strftime("%Y%m%d"))
        rng = np.random.default_rng(seed)
        names = list(best.index)
        for round_id in range(self.search_rounds):
            candidate = best.copy()
            i, j = rng.choice(len(names), size=2, replace=False)
            amount = self.step_size * (0.5 ** (round_id / max(self.search_rounds, 1)))
            amount = min(amount, float(candidate.iloc[i]))
            candidate.iloc[i] -= amount
            candidate.iloc[j] += amount
            candidate = self._repair_weights(candidate)
            value = self._objective(candidate, scores, returns, current_weights)
            if value > best_value:
                best = candidate
                best_value = value
        return best

    def generate_target_weight_position(
        self,
        score,
        current: Position,
        trade_start_time,
        trade_end_time,
    ):
        if isinstance(score, pd.DataFrame):
            score = score.iloc[:, 0]
        score = score.replace([np.inf, -np.inf], np.nan).dropna().sort_values(ascending=False)
        candidates = self._tradable_filter(score.index, trade_start_time, trade_end_time)
        score = self._neutralized_scores(score.reindex(candidates), trade_start_time)
        candidates = score.head(self.candidate_pool).index.tolist()
        if not candidates:
            return {}

        returns = self._history_returns(candidates, trade_start_time)
        if returns.empty:
            selected = candidates[: self.topk]
        else:
            downside = returns.clip(upper=0).std(axis=0).replace(0, np.nan)
            risk_adjusted = score.reindex(candidates) / downside.reindex(candidates).fillna(downside.median())
            selected = risk_adjusted.sort_values(ascending=False).head(self.topk).index.tolist()
        selected = self._tradable_filter(selected, trade_start_time, trade_end_time)
        if not selected:
            return {}

        selected_scores = score.reindex(selected)
        selected_returns = returns.reindex(columns=selected).fillna(0.0)
        current_weights = self._current_weights(current, selected)
        weights = self._optimize_weights(selected_scores, selected_returns, current_weights, trade_start_time)
        return {stock: float(weight) for stock, weight in weights.items() if weight > 0}


class FullPortfolioStrategy(WeightStrategyBase):
    """Full portfolio-construction strategy for fusion model scores.

    Pipeline:
    1. use fusion prediction score from signal date;
    2. filter tradability/liquidity/history;
    3. cross-sectionally calibrate and neutralize scores;
    4. build a top candidate pool;
    5. estimate a historical shrinkage risk model;
    6. optimize alpha/risk/CVaR/turnover/exposure objective;
    7. enforce weight, turnover, and 80% invested constraints;
    8. return target weights to Qlib's order generator for next-day execution.
    """

    def __init__(
        self,
        *,
        signal=None,
        risk_degree: float = 0.95,
        min_risk_degree: float = 0.80,
        max_risk_degree: float = 0.98,
        candidate_pool: int = 100,
        target_positions: int = 50,
        min_positions: int = 30,
        max_positions: int = 80,
        min_weight: float = 0.005,
        max_weight: float = 0.05,
        max_daily_turnover: float = 0.30,
        hold_keep_rank: int = 150,
        rebalance_threshold: float = 0.005,
        risk_window: int = 60,
        prefilter_pool: int = 0,
        min_price: float = 2.0,
        min_liquidity_quantile: float = 0.20,
        min_history_coverage: float = 0.80,
        score_clip: float = 3.0,
        rank_weight: float = 0.50,
        neutralize_exposures: str | None = "default",
        risk_objective: str = "empirical_cvar",
        variance_aversion: float = 0.40,
        cvar_aversion: float = 2.0,
        wcvar_aversion: float = 0.0,
        wcvar_epsilon: float = 0.05,
        cvar_alpha: float = 0.95,
        turnover_penalty: float = 0.20,
        concentration_penalty: float = 0.05,
        exposure_penalty: float = 0.10,
        covariance_shrinkage: float = 0.35,
        optimizer_steps: int = 120,
        step_size: float = 0.08,
        parameter_model_checkpoint: str | None = None,
        parameter_model_hidden_size: int = 32,
        parameter_model_device: str = "cpu",
        sector_filter: bool = False,
        sector_map_path: str = "data/basic.csv",
        top_sectors: int = 5,
        sector_min_size: int = 20,
        sector_min_keep_stocks: int = 80,
        sector_max_keep_stocks: int = 300,
        sector_score_weight: float = 0.35,
        sector_top_score_weight: float = 0.10,
        sector_momentum_5_weight: float = 0.15,
        sector_momentum_20_weight: float = 0.20,
        sector_volatility_weight: float = 0.35,
        sector_breadth_weight: float = 0.10,
        sector_liquidity_weight: float = 0.05,
        sector_downside_penalty: float = 0.10,
        sector_extreme_vol_penalty: float = 0.08,
        sector_vol_target: float = 0.020,
        only_tradable: bool = True,
        **kwargs,
    ):
        # The portfolio policy returns actual account weights whose sum is the
        # dynamic investment ratio. Keep Qlib's outer risk degree at 100% to
        # avoid multiplying the target weights by a fixed 80%.
        kwargs.setdefault("risk_degree", 1.0)
        super().__init__(signal=signal, **kwargs)
        self.risk_window = int(risk_window)
        self.prefilter_pool = int(prefilter_pool)
        self.only_tradable = bool(only_tradable)
        self.sector_selector = (
            SectorSelector(
                SectorSelectorConfig(
                    enabled=True,
                    sector_map_path=sector_map_path,
                    top_sectors=int(top_sectors),
                    min_sector_size=int(sector_min_size),
                    min_keep_stocks=int(sector_min_keep_stocks),
                    max_keep_stocks=int(sector_max_keep_stocks),
                    score_weight=float(sector_score_weight),
                    top_score_weight=float(sector_top_score_weight),
                    momentum_5_weight=float(sector_momentum_5_weight),
                    momentum_20_weight=float(sector_momentum_20_weight),
                    volatility_weight=float(sector_volatility_weight),
                    breadth_weight=float(sector_breadth_weight),
                    liquidity_weight=float(sector_liquidity_weight),
                    downside_penalty=float(sector_downside_penalty),
                    extreme_vol_penalty=float(sector_extreme_vol_penalty),
                    vol_target=float(sector_vol_target),
                )
            )
            if sector_filter
            else None
        )
        constraints = PortfolioConstraints(
            risk_degree=float(risk_degree),
            min_risk_degree=float(min_risk_degree),
            max_risk_degree=float(max_risk_degree),
            candidate_pool=int(candidate_pool),
            target_positions=int(target_positions),
            min_positions=int(min_positions),
            max_positions=int(max_positions),
            min_weight=float(min_weight),
            max_weight=float(max_weight),
            max_daily_turnover=float(max_daily_turnover),
            hold_keep_rank=int(hold_keep_rank),
            rebalance_threshold=float(rebalance_threshold),
        )
        objective = ObjectiveConfig(
            risk_objective=risk_objective,
            variance_aversion=float(variance_aversion),
            cvar_aversion=float(cvar_aversion),
            wcvar_aversion=float(wcvar_aversion),
            wcvar_epsilon=float(wcvar_epsilon),
            turnover_penalty=float(turnover_penalty),
            concentration_penalty=float(concentration_penalty),
            exposure_penalty=float(exposure_penalty),
            cvar_alpha=float(cvar_alpha),
            covariance_shrinkage=float(covariance_shrinkage),
            optimizer_steps=int(optimizer_steps),
            step_size=float(step_size),
        )
        if parameter_model_checkpoint:
            parameter_model = TorchStrategyParameterModel(
                parameter_model_checkpoint,
                hidden_size=int(parameter_model_hidden_size),
                device=parameter_model_device,
            )
        else:
            parameter_model = HeuristicStrategyParameterModel()
        self.policy = PortfolioPolicy(
            constraints=constraints,
            objective=objective,
            universe_filter=UniverseFilter(
                min_price=min_price,
                min_liquidity_quantile=min_liquidity_quantile,
                min_history_coverage=min_history_coverage,
            ),
            score_calibrator=ScoreCalibrator(
                clip=score_clip,
                rank_weight=rank_weight,
                neutralize_exposures=parse_exposure_list(neutralize_exposures),
            ),
            parameter_model=parameter_model,
        )

    def _tradable_map(self, stocks: list[str], trade_start_time, trade_end_time) -> pd.Series:
        if not self.only_tradable:
            return pd.Series(True, index=stocks)
        values = {}
        for stock in stocks:
            values[stock] = self.trade_exchange.is_stock_tradable(
                stock_id=stock,
                start_time=trade_start_time,
                end_time=trade_end_time,
            )
        return pd.Series(values, dtype=bool)

    def _current_actual_weights(self, current: Position) -> pd.Series:
        weights = current.get_stock_weight_dict(only_stock=False)
        return pd.Series({stock: float(weight) for stock, weight in weights.items()})

    def _fetch_history(self, stocks: list[str], signal_time) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        if not stocks:
            return pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float)

        end_time = pd.Timestamp(signal_time)
        start_time = end_time - pd.Timedelta(days=max(self.risk_window * 3, 120))
        fields = ["$close", "$money", "$turnover_rate", "$volume_ratio", "$total_mv", "$circ_mv"]
        data = D.features(
            stocks,
            fields,
            start_time=start_time,
            end_time=end_time,
            freq="day",
            disk_cache=True,
        )
        if data.empty:
            return pd.DataFrame(), pd.DataFrame(index=stocks), pd.Series(dtype=float)

        close = data["$close"].unstack("instrument").reindex(columns=stocks)
        returns = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).tail(self.risk_window)
        money = data["$money"].unstack("instrument").reindex(columns=stocks)
        liquidity = money.tail(20).mean().fillna(0.0)

        latest = data.groupby("instrument").tail(1).reset_index(level="datetime", drop=True)
        exposures = pd.DataFrame(index=stocks)
        exposures["price"] = latest["$close"].reindex(stocks).astype(float)
        exposures["log_mcap"] = np.log1p(latest["$total_mv"].reindex(stocks).clip(lower=0).astype(float))
        exposures["log_amount"] = np.log1p(liquidity.reindex(stocks).clip(lower=0).astype(float))
        exposures["turnover"] = latest["$turnover_rate"].reindex(stocks).astype(float)
        exposures["volume_ratio"] = latest["$volume_ratio"].reindex(stocks).astype(float)
        exposures["volatility"] = returns.std().reindex(stocks).astype(float)
        return returns, exposures, liquidity

    def _market_state(self, score: pd.Series, current: Position, trade_start_time, trade_end_time) -> MarketState:
        score = score.astype(float).replace([np.inf, -np.inf], np.nan).dropna().sort_values(ascending=False)
        current_weights = self._current_actual_weights(current)
        if self.prefilter_pool > 0:
            seed_names = list(score.head(self.prefilter_pool).index)
        else:
            seed_names = list(score.index)
        seed_names.extend([stock for stock in current_weights.index if stock not in seed_names])
        seed_names = list(dict.fromkeys(seed_names))

        signal_time = get_pre_trading_date(pd.Timestamp(trade_start_time), future=True)
        returns, exposures, liquidity = self._fetch_history(seed_names, signal_time)
        tradable = self._tradable_map(seed_names, trade_start_time, trade_end_time)
        return MarketState(
            score=score.reindex(seed_names).dropna(),
            history_returns=returns,
            exposures=exposures,
            liquidity=liquidity,
            tradable=tradable,
            current_weight=current_weights,
        )

    def generate_target_weight_position(self, score, current: Position, trade_start_time, trade_end_time):
        if isinstance(score, pd.DataFrame):
            score = score.iloc[:, 0]
        state = self._market_state(score, current, trade_start_time, trade_end_time)
        if self.sector_selector is not None:
            state = self.sector_selector.filter_state(state)
        decision = self.policy.construct(state)
        if decision.weights.empty:
            return {}
        return {stock: float(weight) for stock, weight in decision.weights.items() if weight > 0}
