from __future__ import annotations

import argparse
import json

import pandas as pd

from .config import load_config, resolve_path
from .metrics import portfolio_stats
from .pipeline import prepare_feature_frame
from .utils import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--scores", default=None)
    return parser.parse_args()


def select_positions(
    scores_today: pd.DataFrame,
    current: set[str],
    hold_count: int,
    replace_count: int,
) -> set[str]:
    ranked = scores_today.sort_values("score", ascending=False)
    if not current:
        return set(ranked.head(hold_count)["ts_code"])

    current_scores = ranked.loc[ranked["ts_code"].isin(current)].sort_values("score")
    sell = set(current_scores.head(replace_count)["ts_code"])
    keep = current - sell
    buy_candidates = ranked.loc[~ranked["ts_code"].isin(keep)]
    buy = set(buy_candidates.head(max(hold_count - len(keep), 0))["ts_code"])
    return set(list(keep | buy)[:hold_count])


def run_backtest(config: dict, scores: pd.DataFrame, prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = config["backtest"]
    hold_count = int(cfg["hold_count"])
    replace_count = int(cfg["replace_count"])
    fee_rate = float(cfg["fee_rate"])
    initial_cash = float(cfg["initial_cash"])
    price_col = cfg["price_column"]

    market = prices[["ts_code", "trade_date", price_col]].rename(columns={price_col: "price"})
    scores = scores.copy()
    scores["trade_date"] = pd.to_datetime(scores["trade_date"])
    dates = sorted(scores["trade_date"].unique())

    equity = initial_cash
    positions: set[str] = set()
    rows = []
    trades = []

    price_map = market.set_index(["trade_date", "ts_code"])["price"]
    for i, date in enumerate(dates[:-1]):
        next_date = dates[i + 1]
        today_scores = scores.loc[scores["trade_date"] == date]
        next_positions = select_positions(today_scores, positions, hold_count, replace_count)
        turnover = len(positions.symmetric_difference(next_positions)) / max(hold_count, 1)
        equity *= 1 - fee_rate * turnover

        daily_returns = []
        for code in next_positions:
            try:
                p0 = float(price_map.loc[(date, code)])
                p1 = float(price_map.loc[(next_date, code)])
            except KeyError:
                continue
            if p0 > 0:
                daily_returns.append(p1 / p0 - 1)
        portfolio_ret = sum(daily_returns) / len(daily_returns) if daily_returns else 0.0
        equity *= 1 + portfolio_ret
        rows.append({"trade_date": next_date, "equity": equity, "return": portfolio_ret})

        sold = sorted(positions - next_positions)
        bought = sorted(next_positions - positions)
        trades.append(
            {
                "trade_date": date,
                "buy": ",".join(bought),
                "sell": ",".join(sold),
                "hold": ",".join(sorted(next_positions)),
            }
        )
        positions = next_positions

    return pd.DataFrame(rows), pd.DataFrame(trades)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    score_file = args.scores or config["backtest"]["score_file"]
    scores = pd.read_csv(resolve_path(score_file))
    prices, _ = prepare_feature_frame(config)
    equity, trades = run_backtest(config, scores, prices)

    output_dir = ensure_dir(resolve_path(config["project"]["output_dir"]) / "backtest")
    equity.to_csv(output_dir / "equity_curve.csv", index=False)
    trades.to_csv(output_dir / "trades.csv", index=False)
    stats = portfolio_stats(equity)
    (output_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

