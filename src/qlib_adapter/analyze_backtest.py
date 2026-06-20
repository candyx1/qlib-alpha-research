from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.qlib_adapter.attribution_diagnostics import (
    DiagnosticsConfig,
    export_position_diagnostics,
    export_sector_exposure,
    export_signal_diagnostics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bt-dir", default="outputs/qlib_backtest_from_pred")
    parser.add_argument("--run-artifacts", default=None, help="Path to mlruns/.../artifacts for pred/ic/ric.")
    parser.add_argument("--output-dir", default="outputs/qlib_analysis")
    parser.add_argument("--provider-uri", default="qlib_data/aifinal_cn")
    parser.add_argument("--benchmark", default="SH000300")
    parser.add_argument("--sector-map-path", default="data/basic.csv")
    parser.add_argument("--skip-diagnostics", action="store_true")
    parser.add_argument("--diagnostics-n-jobs", type=int, default=1)
    return parser.parse_args()


def annualized_summary(report: pd.DataFrame) -> pd.Series:
    daily_ret = report["return"] - report.get("cost", 0)
    equity = (1 + daily_ret).cumprod()
    drawdown = equity / equity.cummax() - 1
    ann_vol = daily_ret.std() * (252**0.5)
    return pd.Series(
        {
            "total_return": equity.iloc[-1] - 1,
            "annual_return": equity.iloc[-1] ** (252 / max(len(equity), 1)) - 1,
            "annual_vol": ann_vol,
            "sharpe": daily_ret.mean() / daily_ret.std() * (252**0.5) if daily_ret.std() else float("nan"),
            "max_drawdown": drawdown.min(),
            "avg_daily_turnover": report["turnover"].mean() if "turnover" in report else float("nan"),
            "total_cost": report["cost"].sum() if "cost" in report else 0.0,
        }
    )


def save_cumulative_return(report: pd.DataFrame, output_dir: Path) -> None:
    strategy_net = (1 + report["return"] - report.get("cost", 0)).cumprod()
    strategy_gross = (1 + report["return"]).cumprod()
    benchmark = (1 + report["bench"]).cumprod() if "bench" in report else None

    ax = strategy_net.plot(figsize=(12, 5), label="strategy net")
    strategy_gross.plot(ax=ax, label="strategy gross", alpha=0.7)
    if benchmark is not None:
        benchmark.plot(ax=ax, label="benchmark")
    ax.set_title("Cumulative Return")
    ax.grid(True)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "cumulative_return.png", dpi=160)
    plt.close()


def save_drawdown(report: pd.DataFrame, output_dir: Path) -> None:
    equity = (1 + report["return"] - report.get("cost", 0)).cumprod()
    drawdown = equity / equity.cummax() - 1
    ax = drawdown.plot(figsize=(12, 4), color="crimson")
    ax.set_title("Drawdown")
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "drawdown.png", dpi=160)
    plt.close()


def save_turnover(report: pd.DataFrame, output_dir: Path) -> None:
    if "turnover" not in report:
        return
    ax = report["turnover"].plot(figsize=(12, 4), alpha=0.8)
    report["turnover"].rolling(20).mean().plot(ax=ax, label="20D MA")
    ax.set_title("Daily Turnover")
    ax.grid(True)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "turnover.png", dpi=160)
    plt.close()


def save_ic(run_artifacts: Path, output_dir: Path) -> pd.DataFrame | None:
    ic_path = run_artifacts / "sig_analysis" / "ic.pkl"
    ric_path = run_artifacts / "sig_analysis" / "ric.pkl"
    if not ic_path.exists() or not ric_path.exists():
        return None

    ic = pd.read_pickle(ic_path)
    ric = pd.read_pickle(ric_path)
    pd.DataFrame({"IC": ic, "RankIC": ric}).to_csv(output_dir / "ic_series.csv")

    ax = ic.plot(figsize=(12, 4), label="IC", alpha=0.8)
    ic.rolling(20).mean().plot(ax=ax, label="IC 20D MA")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("IC")
    ax.grid(True)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "ic.png", dpi=160)
    plt.close()

    ax = ric.plot(figsize=(12, 4), label="Rank IC", alpha=0.8)
    ric.rolling(20).mean().plot(ax=ax, label="Rank IC 20D MA")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Rank IC")
    ax.grid(True)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "rank_ic.png", dpi=160)
    plt.close()

    return pd.DataFrame(
        {
            "mean": {"IC": ic.mean(), "RankIC": ric.mean()},
            "std": {"IC": ic.std(), "RankIC": ric.std()},
            "ir": {"IC": ic.mean() / ic.std(), "RankIC": ric.mean() / ric.std()},
        }
    )


def export_positions(positions, output_dir: Path) -> None:
    if isinstance(positions, pd.DataFrame):
        positions.to_csv(output_dir / "positions.csv")
        return
    if not isinstance(positions, dict):
        pd.Series({"type": type(positions).__name__}).to_csv(output_dir / "positions_info.csv")
        return

    rows = []
    for dt, pos in positions.items():
        position_obj = getattr(pos, "position", pos)
        if isinstance(position_obj, dict):
            codes = [code for code, detail in position_obj.items() if code != "cash"]
        else:
            codes = list(position_obj)
        rows.append({"datetime": dt, "hold_count": len(codes), "holdings": ",".join(map(str, codes))})
    pd.DataFrame(rows).to_csv(output_dir / "positions.csv", index=False)


def write_summary(output_dir: Path, summary: pd.Series, qlib_analysis, ic_summary, attribution_summary=None) -> None:
    def markdown_frame(df: pd.DataFrame) -> str:
        df = df.reset_index()
        columns = [str(col) for col in df.columns]
        rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
        for _, row in df.iterrows():
            values = []
            for value in row:
                if isinstance(value, float):
                    values.append(f"{value:.6g}")
                else:
                    values.append(str(value))
            rows.append("| " + " | ".join(values) + " |")
        return "\n".join(rows)

    lines = ["# Qlib Backtest Analysis", ""]
    lines.append("## Local Summary")
    lines.append(markdown_frame(summary.to_frame("value")))
    lines.append("")
    if isinstance(qlib_analysis, pd.DataFrame):
        lines.append("## Qlib Portfolio Analysis")
        lines.append(markdown_frame(qlib_analysis))
        lines.append("")
    if ic_summary is not None:
        lines.append("## Signal IC Summary")
        lines.append(markdown_frame(ic_summary))
        lines.append("")
    if attribution_summary is not None:
        lines.append("## Attribution Diagnostics")
        lines.append(markdown_frame(attribution_summary))
        lines.append("")
    lines.append("## Figures")
    for name in ["cumulative_return.png", "drawdown.png", "turnover.png", "ic.png", "rank_ic.png"]:
        if (output_dir / name).exists():
            lines.append(f"- `{name}`")
    (output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    bt_dir = Path(args.bt_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report = pd.read_pickle(bt_dir / "report_normal_1day.pkl")
    positions = pd.read_pickle(bt_dir / "positions_normal_1day.pkl")
    qlib_analysis_path = bt_dir / "port_analysis_1day.pkl"
    qlib_analysis = pd.read_pickle(qlib_analysis_path) if qlib_analysis_path.exists() else None

    report.to_csv(output_dir / "report_normal_1day.csv")
    if isinstance(qlib_analysis, pd.DataFrame):
        qlib_analysis.to_csv(output_dir / "port_analysis_1day.csv")
    export_positions(positions, output_dir)
    if not args.skip_diagnostics:
        export_position_diagnostics(positions, report, output_dir)
        export_sector_exposure(positions, output_dir, sector_map_path=args.sector_map_path)

    summary = annualized_summary(report)
    summary.to_csv(output_dir / "summary_metrics.csv")
    save_cumulative_return(report, output_dir)
    save_drawdown(report, output_dir)
    save_turnover(report, output_dir)

    ic_summary = None
    attribution_summary = None
    pred = None
    if args.run_artifacts:
        run_artifacts = Path(args.run_artifacts)
        ic_summary = save_ic(run_artifacts, output_dir)
        pred_path = run_artifacts / "pred.pkl"
        if pred_path.exists():
            pred = pd.read_pickle(pred_path)
            pred.to_csv(output_dir / "pred.csv")
    else:
        pred_path = bt_dir / "pred.pkl"
        if pred_path.exists():
            pred = pd.read_pickle(pred_path)

    if pred is not None and not args.skip_diagnostics:
        import qlib
        from qlib.config import REG_CN

        qlib.init(provider_uri=args.provider_uri, region=REG_CN)
        _, attribution_summary = export_signal_diagnostics(
            pred,
            output_dir,
            DiagnosticsConfig(
                provider_uri=args.provider_uri,
                benchmark=args.benchmark,
                sector_map_path=args.sector_map_path,
                n_jobs=args.diagnostics_n_jobs,
            ),
        )

    write_summary(output_dir, summary, qlib_analysis, ic_summary, attribution_summary)
    print(f"Saved analysis files to {output_dir}")


if __name__ == "__main__":
    main()
