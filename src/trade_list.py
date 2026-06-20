from __future__ import annotations

import argparse

import pandas as pd

from .config import load_config, resolve_path
from .utils import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--scores", default="outputs/predictions/latest_scores.csv")
    parser.add_argument("--current-holdings", default=None, help="CSV with ts_code column.")
    parser.add_argument("--output", default="outputs/trade_list.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    scores = pd.read_csv(resolve_path(args.scores)).sort_values("score", ascending=False)
    hold_count = int(config["backtest"]["hold_count"])
    replace_count = int(config["backtest"]["replace_count"])

    current = set()
    if args.current_holdings:
        holdings = pd.read_csv(resolve_path(args.current_holdings))
        current = set(holdings["ts_code"].astype(str))

    if current:
        current_scores = scores.loc[scores["ts_code"].astype(str).isin(current)].sort_values("score")
        sell = set(current_scores.head(replace_count)["ts_code"].astype(str))
        keep = current - sell
        buy_pool = scores.loc[~scores["ts_code"].astype(str).isin(keep)]
        buy = set(buy_pool.head(max(hold_count - len(keep), 0))["ts_code"].astype(str))
    else:
        sell = set()
        keep = set()
        buy = set(scores.head(hold_count)["ts_code"].astype(str))

    rows = []
    for code in sorted(sell):
        rows.append({"action": "SELL", "ts_code": code})
    for code in sorted(buy):
        rows.append({"action": "BUY", "ts_code": code})
    for code in sorted(keep):
        rows.append({"action": "HOLD", "ts_code": code})

    output = resolve_path(args.output)
    ensure_dir(output.parent)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Saved trade list to {output}")


if __name__ == "__main__":
    main()

