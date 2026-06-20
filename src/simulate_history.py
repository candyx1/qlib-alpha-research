from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .backtest import run_backtest
from .config import load_config, resolve_path
from .data_panel import load_panel
from .factor_mining.level2 import add_level2_factors
from .factor_mining.ops import add_forward_label
from .metrics import ic_summary, portfolio_stats
from .utils import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--scores", default=None, help="Optional model score file. If absent, use selected factors.")
    parser.add_argument("--factor-summary", default="outputs/factors/level2_factors.csv")
    parser.add_argument("--output-dir", default="outputs/history_simulation")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    return parser.parse_args()


def factor_score(panel: pd.DataFrame, factor_summary_path: str, top_k: int = 10) -> pd.DataFrame:
    frame, factors = add_level2_factors(panel)
    summary_path = resolve_path(factor_summary_path)
    if summary_path.exists():
        summary = pd.read_csv(summary_path).dropna(subset=["ic_mean"])
        summary = summary.head(top_k)
        selected = [f for f in summary["factor"] if f in frame.columns]
        signs = {row["factor"]: np.sign(row["ic_mean"]) or 1.0 for _, row in summary.iterrows()}
    else:
        selected = factors[:top_k]
        signs = {f: 1.0 for f in selected}

    if not selected:
        raise RuntimeError("No factors are available for historical simulation.")

    score_parts = []
    for factor in selected:
        grouped = frame.groupby("trade_date")[factor]
        z = (frame[factor] - grouped.transform("mean")) / grouped.transform("std").replace(0, np.nan)
        score_parts.append(z.fillna(0) * signs[factor])
    frame["score"] = sum(score_parts) / len(score_parts)
    return frame[["ts_code", "trade_date", "score", "label"]].dropna()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    sim_cfg = config["simulation"]
    output_dir = ensure_dir(resolve_path(args.output_dir))

    start = args.start or sim_cfg["sim_start"]
    end = args.end or sim_cfg["sim_end"]
    panel = load_panel(
        root=config["data"].get("root", "data"),
        start=start,
        end=end,
    )
    panel = add_forward_label(panel, int(config["features"]["label_horizon"]))
    panel["raw_close"] = panel["close"]

    if args.scores:
        scores = pd.read_csv(resolve_path(args.scores))
        scores["trade_date"] = pd.to_datetime(scores["trade_date"])
        scores = scores.loc[
            (scores["trade_date"] >= pd.Timestamp(start))
            & (scores["trade_date"] <= pd.Timestamp(end))
        ]
    else:
        scores = factor_score(panel, args.factor_summary)

    equity, trades = run_backtest(config, scores, panel)
    equity.to_csv(output_dir / "equity_curve.csv", index=False)
    trades.to_csv(output_dir / "trades.csv", index=False)
    scores.to_csv(output_dir / "scores.csv", index=False)

    stats = portfolio_stats(equity)
    if "label" in scores.columns:
        stats.update(ic_summary(scores.dropna(subset=["label"])))
    (output_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
