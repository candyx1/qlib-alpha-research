from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/core_ablation")
    parser.add_argument("--output", default=None)
    parser.add_argument("--n-jobs", type=int, default=1)
    return parser.parse_args()


def read_metric(analysis: pd.DataFrame, series: str, metric: str) -> float:
    try:
        value = analysis.loc[(series, metric), "risk"]
    except KeyError:
        return float("nan")
    return float(value)


def summarize_one(path: Path) -> dict:
    analysis_path = path / "port_analysis_1day.pkl"
    report_path = path / "report_normal_1day.pkl"
    if not analysis_path.exists():
        raise FileNotFoundError(analysis_path)

    analysis = pd.read_pickle(analysis_path)
    report = pd.read_pickle(report_path) if report_path.exists() else pd.DataFrame()
    gross_ann = read_metric(analysis, "excess_return_without_cost", "annualized_return")
    net_ann = read_metric(analysis, "excess_return_with_cost", "annualized_return")
    avg_turnover = float(report["turnover"].mean()) if "turnover" in report else float("nan")
    total_cost = float(report["cost"].sum()) if "cost" in report else float("nan")

    return {
        "experiment": path.name,
        "net_excess_ann": net_ann,
        "net_ir": read_metric(analysis, "excess_return_with_cost", "information_ratio"),
        "net_max_drawdown": read_metric(analysis, "excess_return_with_cost", "max_drawdown"),
        "gross_excess_ann": gross_ann,
        "cost_drag_ann": gross_ann - net_ann,
        "avg_daily_turnover": avg_turnover,
        "total_cost": total_cost,
        "benchmark_ann": read_metric(analysis, "benchmark", "annualized_return"),
        "benchmark_ir": read_metric(analysis, "benchmark", "information_ratio"),
        "benchmark_max_drawdown": read_metric(analysis, "benchmark", "max_drawdown"),
    }


def markdown_table(frame: pd.DataFrame) -> str:
    display = frame.copy()
    numeric_cols = display.select_dtypes(include="number").columns
    for col in numeric_cols:
        display[col] = display[col].map(lambda value: "" if pd.isna(value) else f"{value:.6f}")
    rows = ["| " + " | ".join(display.columns) + " |", "| " + " | ".join(["---"] * len(display.columns)) + " |"]
    for _, row in display.iterrows():
        rows.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(rows)


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    output = Path(args.output) if args.output else root / "summary.csv"
    children = [child for child in sorted(root.iterdir()) if child.is_dir() and (child / "port_analysis_1day.pkl").exists()]
    n_jobs = max(int(args.n_jobs), 1)
    if n_jobs == 1:
        rows = [summarize_one(child) for child in children]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            rows = list(pool.map(summarize_one, children))
    if not rows:
        raise SystemExit(f"No backtest outputs found under {root}")

    table = pd.DataFrame(rows).sort_values(["net_excess_ann", "net_ir"], ascending=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    (output.parent / "summary.md").write_text("# Core Ablation Summary\n\n" + markdown_table(table) + "\n", encoding="utf-8")
    print(table.to_string(index=False))
    print(f"Saved summary to {output}")


if __name__ == "__main__":
    main()
