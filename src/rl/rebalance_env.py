from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.backtest import select_positions


@dataclass
class RebalanceState:
    spread_bin: int
    vol_bin: int
    turnover_bin: int

    def as_tuple(self) -> tuple[int, int, int]:
        return self.spread_bin, self.vol_bin, self.turnover_bin


class RebalanceEnv:
    def __init__(
        self,
        scores: pd.DataFrame,
        prices: pd.DataFrame,
        hold_count: int,
        actions: list[int],
        fee_rate: float = 0.0003,
        risk_penalty: float = 0.1,
        price_col: str = "raw_close",
    ):
        self.scores = scores.copy()
        self.scores["trade_date"] = pd.to_datetime(self.scores["trade_date"])
        self.prices = prices.copy()
        self.prices["trade_date"] = pd.to_datetime(self.prices["trade_date"])
        self.hold_count = hold_count
        self.actions = actions
        self.fee_rate = fee_rate
        self.risk_penalty = risk_penalty
        self.price_col = price_col
        self.dates = sorted(self.scores["trade_date"].unique())
        self.price_map = self.prices.set_index(["trade_date", "ts_code"])[price_col]
        self.reset()

    def reset(self):
        self.idx = 0
        self.positions: set[str] = set()
        self.prev_turnover = 0.0
        return self._state()

    def _today_scores(self) -> pd.DataFrame:
        return self.scores.loc[self.scores["trade_date"] == self.dates[self.idx]]

    def _state(self) -> tuple[int, int, int]:
        today = self._today_scores().sort_values("score", ascending=False)
        top = today.head(max(self.hold_count, 1))["score"]
        bottom = today.tail(max(self.hold_count, 1))["score"]
        spread = float(top.mean() - bottom.mean()) if len(today) else 0.0
        vol = float(today["score"].std()) if len(today) else 0.0
        spread_bin = int(np.digitize(spread, [-0.01, 0.0, 0.01, 0.03]))
        vol_bin = int(np.digitize(vol, [0.001, 0.005, 0.02, 0.05]))
        turnover_bin = int(np.digitize(self.prev_turnover, [0.1, 0.3, 0.6]))
        return RebalanceState(spread_bin, vol_bin, turnover_bin).as_tuple()

    def step(self, action_index: int):
        replace_count = int(self.actions[action_index])
        date = self.dates[self.idx]
        next_date = self.dates[self.idx + 1]
        next_positions = select_positions(self._today_scores(), self.positions, self.hold_count, replace_count)
        turnover = len(self.positions.symmetric_difference(next_positions)) / max(self.hold_count, 1)

        daily_returns = []
        for code in next_positions:
            try:
                p0 = float(self.price_map.loc[(date, code)])
                p1 = float(self.price_map.loc[(next_date, code)])
            except KeyError:
                continue
            if p0 > 0:
                daily_returns.append(p1 / p0 - 1)

        portfolio_ret = float(np.mean(daily_returns)) if daily_returns else 0.0
        risk = float(np.std(daily_returns)) if daily_returns else 0.0
        reward = portfolio_ret - self.fee_rate * turnover - self.risk_penalty * risk
        self.positions = next_positions
        self.prev_turnover = turnover
        self.idx += 1
        done = self.idx >= len(self.dates) - 1
        return self._state(), reward, done, {"date": date, "replace_count": replace_count, "return": portfolio_ret}

