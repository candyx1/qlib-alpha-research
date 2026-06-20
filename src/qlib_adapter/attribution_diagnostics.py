from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.qlib_models.portfolio_model import robust_zscore
from src.qlib_models.sector_model import load_industry_map


STYLE_EXPOSURES = ("log_mcap", "log_amount", "turnover", "volatility")


@dataclass(frozen=True)
class DiagnosticsConfig:
    provider_uri: str = "qlib_data/aifinal_cn"
    benchmark: str = "SH000300"
    sector_map_path: str = "data/basic.csv"
    label_horizon: int = 1
    top_quantile: float = 0.2
    min_daily_obs: int = 30
    n_jobs: int = 1


def _as_score_series(pred: pd.DataFrame | pd.Series) -> pd.Series:
    if isinstance(pred, pd.DataFrame):
        if "score" in pred.columns:
            score = pred["score"]
        else:
            score = pred.iloc[:, 0]
    else:
        score = pred
    score = score.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if not isinstance(score.index, pd.MultiIndex):
        raise ValueError("pred must be indexed by datetime/instrument MultiIndex.")
    names = list(score.index.names)
    if "datetime" not in names or "instrument" not in names:
        score.index = score.index.set_names(["datetime", "instrument"])
    return score.sort_index()


def _position_weights(position) -> dict[str, float]:
    if hasattr(position, "get_stock_weight_dict"):
        weights = position.get_stock_weight_dict(only_stock=True)
        return {str(stock): float(weight) for stock, weight in weights.items() if float(weight) > 0}

    position_obj = getattr(position, "position", position)
    if not isinstance(position_obj, dict):
        return {}

    raw = {}
    total_amount = 0.0
    for stock, detail in position_obj.items():
        if stock == "cash":
            continue
        if isinstance(detail, dict):
            if "weight" in detail:
                raw[str(stock)] = float(detail["weight"])
            elif "amount" in detail:
                amount = float(detail["amount"])
                raw[str(stock)] = amount
                total_amount += amount
            else:
                raw[str(stock)] = 1.0
        else:
            raw[str(stock)] = 1.0

    if total_amount > 0 and sum(raw.values()) > 1.5:
        return {stock: value / total_amount for stock, value in raw.items() if value > 0}
    total = sum(raw.values())
    return {stock: value / total for stock, value in raw.items() if total > 0 and value > 0}


def export_position_diagnostics(positions, report: pd.DataFrame, output_dir: Path) -> pd.DataFrame | None:
    if not isinstance(positions, dict):
        return None

    rows = []
    holdings = []
    for dt, position in positions.items():
        weights = pd.Series(_position_weights(position), dtype=float)
        weights = weights[weights > 0].sort_values(ascending=False)
        rows.append(
            {
                "datetime": pd.Timestamp(dt),
                "hold_count": int(len(weights)),
                "gross_weight": float(weights.sum()) if not weights.empty else 0.0,
                "max_weight": float(weights.max()) if not weights.empty else 0.0,
                "top5_weight": float(weights.head(5).sum()) if not weights.empty else 0.0,
                "hhi": float((weights**2).sum()) if not weights.empty else 0.0,
            }
        )
        for stock, weight in weights.items():
            holdings.append({"datetime": pd.Timestamp(dt), "instrument": stock, "weight": float(weight)})

    daily = pd.DataFrame(rows).sort_values("datetime")
    if not report.empty:
        report_cols = [col for col in ["return", "bench", "cost", "turnover"] if col in report.columns]
        daily = daily.merge(
            report[report_cols].reset_index().rename(columns={report.index.name or "index": "datetime"}),
            on="datetime",
            how="left",
        )
    daily.to_csv(output_dir / "position_diagnostics.csv", index=False)
    if holdings:
        pd.DataFrame(holdings).to_csv(output_dir / "holding_weights.csv", index=False)
    return daily


def _fetch_signal_frame(score: pd.Series, config: DiagnosticsConfig) -> pd.DataFrame:
    from qlib.data import D

    dates = pd.Index(score.index.get_level_values("datetime")).unique().sort_values()
    instruments = pd.Index(score.index.get_level_values("instrument")).unique().tolist()
    start = pd.Timestamp(dates.min())
    end = pd.Timestamp(dates.max()) + pd.Timedelta(days=max(10, config.label_horizon * 4 + 5))
    fields = ["$close", "$money", "$turnover_rate", "$volume_ratio", "$total_mv", "$circ_mv"]
    data = D.features(instruments, fields, start_time=start, end_time=end, freq="day", disk_cache=True)
    if data.empty:
        return pd.DataFrame(index=score.index)

    close = data["$close"].unstack("instrument")
    fwd = close.shift(-config.label_horizon - 1) / close.shift(-1) - 1.0
    label = fwd.stack(dropna=False).rename("label")

    amount = data["$money"].unstack("instrument").rolling(20, min_periods=1).mean().stack(dropna=False)
    close_field = data["$close"].rename("price")
    total_mv = data["$total_mv"].rename("total_mv")
    frame = pd.concat(
        [
            score.rename("score"),
            label,
            np.log1p(total_mv.clip(lower=0)).rename("log_mcap"),
            np.log1p(amount.clip(lower=0)).rename("log_amount"),
            data["$turnover_rate"].rename("turnover"),
            data["$volume_ratio"].rename("volume_ratio"),
            close_field,
        ],
        axis=1,
    ).reindex(score.index)

    ret = close.pct_change(fill_method=None).rolling(60, min_periods=20).std().stack(dropna=False)
    frame["volatility"] = ret.reindex(frame.index)
    return frame.replace([np.inf, -np.inf], np.nan)


def _neutralize_daily(group: pd.DataFrame) -> pd.Series:
    cols = [col for col in STYLE_EXPOSURES if col in group.columns]
    frame = group[["score", *cols]].dropna()
    if len(frame) < max(30, len(cols) + 3) or not cols:
        return group["score"]
    x = pd.concat([robust_zscore(frame[col]).rename(col) for col in cols], axis=1).dropna()
    y = robust_zscore(frame["score"]).reindex(x.index).dropna()
    x = x.reindex(y.index)
    if len(y) < max(30, len(cols) + 3):
        return group["score"]
    design = np.column_stack([np.ones(len(x)), x.to_numpy(dtype=float)])
    beta, *_ = np.linalg.lstsq(design, y.to_numpy(dtype=float), rcond=None)
    residual = y - design @ beta
    out = group["score"].copy()
    out.loc[residual.index] = residual
    return out


def _corr(x: pd.Series, y: pd.Series, method: str = "pearson") -> float:
    frame = pd.concat([x, y], axis=1).dropna()
    if len(frame) < 3:
        return float("nan")
    return float(frame.iloc[:, 0].corr(frame.iloc[:, 1], method=method))


def _daily_signal_metrics(group: pd.DataFrame, top_quantile: float, min_obs: int) -> dict:
    clean = group.dropna(subset=["score", "label"])
    if len(clean) < min_obs:
        return {
            "coverage": len(clean),
            "raw_ic": np.nan,
            "raw_rank_ic": np.nan,
            "neutral_rank_ic": np.nan,
            "top_bottom_return": np.nan,
            "top_hit_rate": np.nan,
        }
    q = max(min(top_quantile, 0.5), 0.01)
    n = max(int(len(clean) * q), 1)
    ranked = clean.sort_values("score", ascending=False)
    top = ranked.head(n)
    bottom = ranked.tail(n)
    return {
        "coverage": len(clean),
        "raw_ic": _corr(clean["score"], clean["label"], "pearson"),
        "raw_rank_ic": _corr(clean["score"], clean["label"], "spearman"),
        "neutral_rank_ic": _corr(clean["neutral_score"], clean["label"], "spearman"),
        "top_bottom_return": float(top["label"].mean() - bottom["label"].mean()),
        "top_hit_rate": float((top["label"] > 0).mean()),
    }


def _diagnose_signal_day(args: tuple) -> tuple[dict, list[dict], dict | None]:
    dt, day, top_quantile, min_daily_obs, industry_map = args
    metrics = _daily_signal_metrics(day, top_quantile, min_daily_obs)
    metrics["datetime"] = dt

    style_rows = []
    for col in STYLE_EXPOSURES:
        if col in day.columns:
            style_rows.append(
                {
                    "datetime": dt,
                    "exposure": col,
                    "score_corr": _corr(day["score"], day[col], "spearman"),
                    "neutral_score_corr": _corr(day["neutral_score"], day[col], "spearman"),
                }
            )

    sector = pd.Series({stock: industry_map.get(str(stock), "UNKNOWN") for stock in day.index}, dtype="object")
    sec_frame = pd.DataFrame({"sector": sector, "score": day["score"], "label": day["label"]}).dropna()
    sector_row = None
    if not sec_frame.empty:
        sec_agg = sec_frame.groupby("sector").agg(score=("score", "mean"), label=("label", "mean"), n=("score", "size"))
        sec_agg = sec_agg[sec_agg["n"] >= 3]
        sector_row = {
            "datetime": dt,
            "sector_count": int(len(sec_agg)),
            "sector_rank_ic": _corr(sec_agg["score"], sec_agg["label"], "spearman"),
        }

    return metrics, style_rows, sector_row


def export_signal_diagnostics(
    pred: pd.DataFrame | pd.Series,
    output_dir: Path,
    config: DiagnosticsConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    score = _as_score_series(pred)
    frame = _fetch_signal_frame(score, config)
    if frame.empty:
        return pd.DataFrame(), pd.DataFrame()

    frame["neutral_score"] = frame.groupby(level="datetime", group_keys=False).apply(_neutralize_daily)
    daily_rows = []
    style_rows = []
    sector_rows = []
    industry_map = load_industry_map(config.sector_map_path)
    tasks = [
        (dt, group.reset_index("datetime", drop=True), config.top_quantile, config.min_daily_obs, industry_map)
        for dt, group in frame.groupby(level="datetime")
    ]
    n_jobs = max(int(config.n_jobs), 1)
    if n_jobs == 1:
        results = [_diagnose_signal_day(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            results = list(pool.map(_diagnose_signal_day, tasks))

    for metrics, day_style_rows, sector_row in results:
        daily_rows.append(metrics)
        style_rows.extend(day_style_rows)
        if sector_row is not None:
            sector_rows.append(sector_row)

    daily = pd.DataFrame(daily_rows).sort_values("datetime")
    style = pd.DataFrame(style_rows).sort_values(["datetime", "exposure"]) if style_rows else pd.DataFrame()
    sector_daily = pd.DataFrame(sector_rows).sort_values("datetime") if sector_rows else pd.DataFrame()

    daily.to_csv(output_dir / "signal_diagnostics_daily.csv", index=False)
    if not style.empty:
        style.to_csv(output_dir / "style_exposure_diagnostics.csv", index=False)
    if not sector_daily.empty:
        sector_daily.to_csv(output_dir / "sector_signal_diagnostics.csv", index=False)

    summary = {
        "raw_ic_mean": daily["raw_ic"].mean(),
        "raw_rank_ic_mean": daily["raw_rank_ic"].mean(),
        "neutral_rank_ic_mean": daily["neutral_rank_ic"].mean(),
        "top_bottom_return_mean": daily["top_bottom_return"].mean(),
        "top_hit_rate_mean": daily["top_hit_rate"].mean(),
        "sector_rank_ic_mean": sector_daily["sector_rank_ic"].mean() if not sector_daily.empty else np.nan,
    }
    if not style.empty:
        style_summary = style.groupby("exposure")[["score_corr", "neutral_score_corr"]].mean()
        for exposure, row in style_summary.iterrows():
            summary[f"style_corr_{exposure}"] = row["score_corr"]
            summary[f"neutral_style_corr_{exposure}"] = row["neutral_score_corr"]

    summary_df = pd.Series(summary, name="value").to_frame()
    summary_df.to_csv(output_dir / "attribution_summary.csv")
    return daily, summary_df


def export_sector_exposure(positions, output_dir: Path, sector_map_path: str = "data/basic.csv") -> pd.DataFrame | None:
    if not isinstance(positions, dict):
        return None
    industry_map = load_industry_map(sector_map_path)
    rows = []
    for dt, position in positions.items():
        weights = _position_weights(position)
        for stock, weight in weights.items():
            rows.append(
                {
                    "datetime": pd.Timestamp(dt),
                    "sector": industry_map.get(str(stock), "UNKNOWN"),
                    "weight": float(weight),
                }
            )
    if not rows:
        return None
    sector = pd.DataFrame(rows).groupby(["datetime", "sector"], as_index=False)["weight"].sum()
    sector.to_csv(output_dir / "sector_exposure.csv", index=False)
    sector_summary = sector.groupby("sector")["weight"].agg(["mean", "max"]).sort_values("mean", ascending=False)
    sector_summary.to_csv(output_dir / "sector_exposure_summary.csv")
    return sector
