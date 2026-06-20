from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.qlib_adapter.analyze_backtest import annualized_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/strategy_compare_mined/fusion_gru")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["topk_dropout", "score_weighted", "wcvar", "full_portfolio"],
        help="Strategy subdirectories under --root.",
    )
    return parser.parse_args()


def qlib_metric(analysis: pd.DataFrame, group: str, metric: str) -> float:
    try:
        value = analysis.loc[(group, metric), "risk"]
    except KeyError:
        return float("nan")
    return float(value)


def load_strategy_summary(root: Path, strategy: str) -> dict:
    bt_dir = root / strategy
    report_path = bt_dir / "report_normal_1day.pkl"
    analysis_path = bt_dir / "port_analysis_1day.pkl"
    if not report_path.exists():
        raise FileNotFoundError(f"Missing {report_path}")

    report = pd.read_pickle(report_path)
    local = annualized_summary(report)
    analysis = pd.read_pickle(analysis_path) if analysis_path.exists() else pd.DataFrame()
    daily_net = report["return"] - report.get("cost", 0)
    daily_excess_net = report["return"] - report.get("bench", 0) - report.get("cost", 0)

    return {
        "strategy": strategy,
        "net_total_return": float(local["total_return"]),
        "net_annual_return": float(local["annual_return"]),
        "net_sharpe": float(local["sharpe"]),
        "net_max_drawdown": float(local["max_drawdown"]),
        "avg_daily_turnover": float(local["avg_daily_turnover"]),
        "total_cost": float(local["total_cost"]),
        "daily_net_mean": float(daily_net.mean()),
        "daily_net_std": float(daily_net.std()),
        "daily_excess_net_mean": float(daily_excess_net.mean()),
        "excess_annual_return_with_cost": qlib_metric(analysis, "excess_return_with_cost", "annualized_return"),
        "excess_ir_with_cost": qlib_metric(analysis, "excess_return_with_cost", "information_ratio"),
        "excess_mdd_with_cost": qlib_metric(analysis, "excess_return_with_cost", "max_drawdown"),
        "excess_annual_return_without_cost": qlib_metric(
            analysis, "excess_return_without_cost", "annualized_return"
        ),
        "excess_ir_without_cost": qlib_metric(analysis, "excess_return_without_cost", "information_ratio"),
        "benchmark_annual_return": qlib_metric(analysis, "benchmark", "annualized_return"),
    }


def markdown_frame(df: pd.DataFrame) -> str:
    rows = []
    columns = [str(col) for col in df.columns]
    rows.append("| " + " | ".join(columns) + " |")
    rows.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for _, row in df.iterrows():
        values = []
        for value in row:
            if isinstance(value, float):
                values.append(f"{value:.6g}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    output_dir = Path(args.output_dir) if args.output_dir else root / "_compare"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for strategy in args.strategies:
        try:
            rows.append(load_strategy_summary(root, strategy))
        except FileNotFoundError as exc:
            print(f"skip {strategy}: {exc}")

    if not rows:
        raise RuntimeError(f"No strategy results found under {root}")

    summary = pd.DataFrame(rows)
    summary = summary.sort_values(
        ["excess_annual_return_with_cost", "excess_ir_with_cost", "net_max_drawdown"],
        ascending=[False, False, False],
    )
    summary.to_csv(output_dir / "strategy_compare_summary.csv", index=False)

    view_cols = [
        "strategy",
        "excess_annual_return_with_cost",
        "excess_ir_with_cost",
        "excess_mdd_with_cost",
        "net_annual_return",
        "net_sharpe",
        "net_max_drawdown",
        "avg_daily_turnover",
        "total_cost",
    ]
    view = summary[view_cols].copy()
    lines = [
        "# Strategy Compare Summary",
        "",
        f"Root: `{root}`",
        "",
        "Sorted by cost-adjusted excess annual return, then cost-adjusted excess IR.",
        "",
        markdown_frame(view),
        "",
    ]
    best = summary.iloc[0]
    lines.extend(
        [
            "## Quick Read",
            "",
            f"- Best cost-adjusted excess annual return: `{best['strategy']}` "
            f"({best['excess_annual_return_with_cost']:.4f}).",
            f"- Its cost-adjusted excess IR is `{best['excess_ir_with_cost']:.4f}` "
            f"and excess max drawdown is `{best['excess_mdd_with_cost']:.4f}`.",
            "- Prefer a strategy only if it improves cost-adjusted return/IR without a disproportionate drawdown or turnover increase.",
            "",
        ]
    )
    (output_dir / "strategy_compare_summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(view.to_string(index=False))
    print(f"Saved compare summary to {output_dir}")


if __name__ == "__main__":
    main()
