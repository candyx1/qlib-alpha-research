from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from qlib.backtest.position import Position
from qlib.contrib.strategy.signal_strategy import WeightStrategyBase

from src.config import resolve_path
from src.data_panel import qlib_symbol
from src.qlib_adapter.blend_pred import cs_rank_zscore, load_score


def load_news_features(path: str | Path) -> pd.DataFrame:
    path = resolve_path(path)
    if path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(path)
    else:
        frame = pd.read_csv(path)
    frame = frame.copy()
    frame["datetime"] = pd.to_datetime(frame["trade_date"])
    frame["instrument"] = frame["ts_code"].map(qlib_symbol)
    return frame.set_index(["datetime", "instrument"]).sort_index()


class NewsGuardRerankTopkStrategy(WeightStrategyBase):
    """TopKDropout-style strategy that uses news only as guard/reranker.

    The base signal remains the old+generated factor score. News is applied only
    inside the base top-N candidate set. Strong negative news blocks new buys,
    but existing holdings are not forcibly liquidated.
    """

    def __init__(
        self,
        *,
        topk: int,
        n_drop: int,
        news_feature_path: str,
        candidate_pool: int = 100,
        risk_degree: float = 1.0,
        block_rule: str = "neg_count_3d",
        neg_count_threshold: float = 1.0,
        neg_sent_threshold: float = -0.5,
        news_beta: float = 0.0,
        neg_beta: float = 0.10,
        event_pos_beta: float = 0.05,
        event_neg_beta: float = 0.10,
        use_event_rules: bool = True,
        only_has_news_adjust: bool = True,
        only_tradable: bool = True,
        **kwargs,
    ):
        kwargs.setdefault("risk_degree", 1.0)
        super().__init__(**kwargs)
        self.topk = int(topk)
        self.n_drop = int(n_drop)
        self.candidate_pool = int(candidate_pool)
        self.risk_degree = float(risk_degree)
        self.block_rule = str(block_rule)
        self.neg_count_threshold = float(neg_count_threshold)
        self.neg_sent_threshold = float(neg_sent_threshold)
        self.news_beta = float(news_beta)
        self.neg_beta = float(neg_beta)
        self.event_pos_beta = float(event_pos_beta)
        self.event_neg_beta = float(event_neg_beta)
        self.use_event_rules = bool(use_event_rules)
        self.only_has_news_adjust = bool(only_has_news_adjust)
        self.only_tradable = bool(only_tradable)
        self.news = load_news_features(news_feature_path)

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
    def _normalize(score: pd.Series) -> pd.Series:
        score = score.astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        std = score.std(ddof=0)
        if np.isfinite(std) and std > 0:
            return (score - score.mean()) / std
        return score - score.mean()

    def _features_for_date(self, date, instruments: pd.Index) -> pd.DataFrame:
        date = pd.Timestamp(date)
        try:
            frame = self.news.loc[date]
        except KeyError:
            return pd.DataFrame(index=instruments)
        return frame.reindex(instruments).fillna(0.0)

    def _negative_risk(self, features: pd.DataFrame) -> pd.Series:
        risk = pd.Series(0.0, index=features.index)
        if "neg_news_count_3d" in features:
            risk += features["neg_news_count_3d"].clip(lower=0.0)
        if "event_negative_score_3d" in features:
            risk += features["event_negative_score_3d"].clip(lower=0.0)
        if "neg_sent_min_3d" in features:
            risk += (-features["neg_sent_min_3d"]).clip(lower=0.0)
        return risk

    def _positive_signal(self, features: pd.DataFrame) -> pd.Series:
        signal = pd.Series(0.0, index=features.index)
        for col in ["sent_decay_3d", "sent_mean_1d"]:
            if col in features:
                signal += features[col].clip(lower=0.0)
        return signal

    def _blocked_new_buys(self, features: pd.DataFrame) -> pd.Series:
        if features.empty:
            return pd.Series(False, index=features.index)
        if self.block_rule == "none":
            return pd.Series(False, index=features.index)
        if self.block_rule == "neg_count_1d" and "neg_news_count_1d" in features:
            return features["neg_news_count_1d"] >= self.neg_count_threshold
        if self.block_rule == "neg_count_3d" and "neg_news_count_3d" in features:
            return features["neg_news_count_3d"] >= self.neg_count_threshold
        if self.block_rule == "neg_sent_min_3d" and "neg_sent_min_3d" in features:
            return features["neg_sent_min_3d"] <= self.neg_sent_threshold
        if self.block_rule == "negative_event" and "event_negative_score_3d" in features:
            return features["event_negative_score_3d"] >= self.neg_count_threshold
        return pd.Series(False, index=features.index)

    def _adjust_scores(self, base: pd.Series, features: pd.DataFrame) -> pd.Series:
        if features.empty:
            return base
        adjusted = base.copy()
        apply_mask = features.get("has_news", pd.Series(1.0, index=features.index)) > 0 if self.only_has_news_adjust else pd.Series(True, index=features.index)
        pos = self._normalize(self._positive_signal(features))
        neg = self._normalize(self._negative_risk(features))
        adjusted.loc[apply_mask] += self.news_beta * pos.reindex(adjusted.index).fillna(0.0).loc[apply_mask]
        adjusted.loc[apply_mask] -= self.neg_beta * neg.reindex(adjusted.index).fillna(0.0).loc[apply_mask]
        if self.use_event_rules and "event_positive_score_3d" in features:
            adjusted.loc[apply_mask] += self.event_pos_beta * self._normalize(features["event_positive_score_3d"]).reindex(adjusted.index).fillna(0.0).loc[apply_mask]
        if self.use_event_rules and "event_negative_score_3d" in features:
            adjusted.loc[apply_mask] -= self.event_neg_beta * self._normalize(features["event_negative_score_3d"]).reindex(adjusted.index).fillna(0.0).loc[apply_mask]
        return adjusted

    def generate_target_weight_position(self, score, current: Position, trade_start_time, trade_end_time):
        if isinstance(score, pd.DataFrame):
            score = score.iloc[:, 0]
        score = score.astype(float).replace([np.inf, -np.inf], np.nan).dropna().sort_values(ascending=False)
        tradable = self._tradable_filter(score.index, trade_start_time, trade_end_time)
        score = score.reindex(tradable).dropna().sort_values(ascending=False)
        if score.empty:
            return {}

        candidates = score.head(max(self.candidate_pool, self.topk)).copy()
        current_weight = current.get_stock_weight_dict(only_stock=False)
        current_names = [stock for stock, weight in current_weight.items() if weight > 0 and stock in score.index]
        for stock in current_names:
            if stock not in candidates.index:
                candidates.loc[stock] = score.loc[stock]

        signal_date = pd.Timestamp(trade_start_time)
        features = self._features_for_date(signal_date, candidates.index)
        adjusted = self._adjust_scores(candidates, features).sort_values(ascending=False)
        blocked = self._blocked_new_buys(features).reindex(adjusted.index).fillna(False)

        current_in_adjusted = [stock for stock in current_names if stock in adjusted.index]
        if not current_in_adjusted:
            buy_pool = adjusted.loc[~blocked].sort_values(ascending=False)
            selected = list(buy_pool.head(self.topk).index)
        else:
            ranked_current = adjusted.reindex(current_in_adjusted).dropna().sort_values(ascending=True)
            sell = set(ranked_current.head(max(self.n_drop, 0)).index)
            keep = [stock for stock in current_in_adjusted if stock not in sell]
            need = max(self.topk - len(keep), 0)
            buy_pool = adjusted.drop(index=keep, errors="ignore")
            buy_pool = buy_pool.loc[~blocked.reindex(buy_pool.index).fillna(False)]
            selected = keep + list(buy_pool.sort_values(ascending=False).head(need).index)
            if len(selected) > self.topk:
                selected = list(adjusted.reindex(selected).sort_values(ascending=False).head(self.topk).index)

        if not selected:
            return {}
        weight = self.risk_degree / len(selected)
        return {stock: float(weight) for stock in selected}
