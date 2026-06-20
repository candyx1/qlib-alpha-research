from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.data_panel import load_panel
from src.factor_mining.factor_combiner import (
    build_factor_frame,
    cs_zscore_columns,
    load_expressions,
    pred_series,
    rank_ic_by_day,
    split_mask,
)
from src.factor_mining.ops import add_forward_label
from src.qlib_adapter.blend_pred import cs_rank_zscore, load_score
from src.utils import ensure_dir


def trading_dates(frame: pd.DataFrame, start: str, end: str) -> pd.DatetimeIndex:
    dates = pd.DatetimeIndex(pd.to_datetime(frame["trade_date"].unique())).sort_values()
    return dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]


def label_safe_train_end(all_dates: pd.DatetimeIndex, asof_date: pd.Timestamp, horizon: int) -> pd.Timestamp | None:
    pos = all_dates.searchsorted(pd.Timestamp(asof_date), side="left")
    label_pos = pos - int(horizon)
    if label_pos < 0:
        return None
    return pd.Timestamp(all_dates[label_pos])


def train_window_start(train_start: str, train_end: pd.Timestamp, window_days: int) -> pd.Timestamp:
    base = pd.Timestamp(train_start)
    if window_days <= 0:
        return base
    return max(base, pd.Timestamp(train_end) - pd.Timedelta(days=int(window_days)))


def recency_weights(dates: pd.Series, train_end: pd.Timestamp, half_life_days: float) -> np.ndarray:
    if half_life_days <= 0:
        return np.ones(len(dates), dtype=float)
    age = (pd.Timestamp(train_end) - pd.to_datetime(dates)).dt.days.clip(lower=0).to_numpy(dtype=float)
    return np.power(0.5, age / float(half_life_days))


def train_weighted_ridge(
    x: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, float]:
    mask = np.isfinite(y) & np.isfinite(x).all(axis=1) & np.isfinite(sample_weight) & (sample_weight > 0)
    x = x[mask]
    y = y[mask]
    w = sample_weight[mask].astype(float)
    if len(x) == 0:
        raise RuntimeError("No finite rows for weighted ridge training.")

    w = w / max(float(w.mean()), 1e-12)
    w_sum = float(w.sum())
    x_mean = (x * w[:, None]).sum(axis=0) / w_sum
    y_mean = float((y * w).sum() / w_sum)
    centered = x - x_mean
    x_std = np.sqrt((w[:, None] * centered * centered).sum(axis=0) / w_sum)
    x_std[x_std == 0] = 1.0
    xs = centered / x_std
    sqrt_w = np.sqrt(w)
    xw = xs * sqrt_w[:, None]
    yw = (y - y_mean) * sqrt_w
    xtx = xw.T @ xw
    reg = np.eye(xtx.shape[0]) * float(alpha)
    coef_scaled = np.linalg.solve(xtx + reg, xw.T @ yw)
    coef = coef_scaled / x_std
    intercept = y_mean - float(x_mean @ coef)
    return coef, intercept


def score_part(part: pd.DataFrame, names: list[str], coef: np.ndarray, intercept: float) -> pd.DataFrame:
    out = part.copy()
    out["score"] = out[names].to_numpy(float) @ coef + float(intercept)
    return out


def align_old_score(old: pd.Series, new: pd.Series) -> tuple[pd.Series, pd.Series, str]:
    index = old.index.intersection(new.index)
    if len(index) > 0:
        return old.loc[index], new.loc[index], "exact"

    if not isinstance(old.index, pd.MultiIndex) or not isinstance(new.index, pd.MultiIndex):
        raise RuntimeError("old_pred and daily new_pred have no overlapping index.")

    old_frame = old.rename("score").reset_index()
    new_frame = new.rename("score").reset_index()
    old_date_col, old_inst_col = old_frame.columns[:2]
    new_date_col, new_inst_col = new_frame.columns[:2]
    old_frame[old_date_col] = pd.to_datetime(old_frame[old_date_col])
    new_frame[new_date_col] = pd.to_datetime(new_frame[new_date_col])

    old_dates = pd.DatetimeIndex(old_frame[old_date_col].unique()).sort_values()
    if old_dates.empty:
        raise RuntimeError("old_pred is empty.")

    old_by_date = {
        pd.Timestamp(dt): part.set_index(old_inst_col)["score"]
        for dt, part in old_frame.groupby(old_date_col, sort=True)
    }

    pieces = []
    source_dates = []
    for new_date, part in new_frame.groupby(new_date_col, sort=True):
        pos = old_dates.searchsorted(pd.Timestamp(new_date), side="right") - 1
        if pos < 0:
            continue
        source_date = pd.Timestamp(old_dates[pos])
        source_dates.append(source_date)
        mapped = part[[new_date_col, new_inst_col]].copy()
        mapped["score"] = mapped[new_inst_col].map(old_by_date[source_date])
        pieces.append(mapped.dropna(subset=["score"]))

    if not pieces:
        raise RuntimeError("old_pred and daily new_pred have no overlapping index.")

    aligned_frame = pd.concat(pieces, ignore_index=True)
    aligned_old = pd.Series(
        aligned_frame["score"].to_numpy(float),
        index=pd.MultiIndex.from_frame(aligned_frame[[new_date_col, new_inst_col]], names=new.index.names),
        name="score",
    ).sort_index()
    index = aligned_old.index.intersection(new.index)
    if len(index) == 0:
        raise RuntimeError("old_pred and daily new_pred have no overlapping index.")

    source_min = min(source_dates).date().isoformat()
    source_max = max(source_dates).date().isoformat()
    return aligned_old.loc[index], new.loc[index], f"asof_old_{source_min}_to_{source_max}"


def blend_with_old(old_pred: str | None, new_pred: pd.Series, lambdas: list[float], output_dir: Path) -> pd.DataFrame:
    rows = []
    if old_pred is None:
        return pd.DataFrame(rows)
    old = cs_rank_zscore(load_score(old_pred))
    new = cs_rank_zscore(new_pred)
    old, new, alignment = align_old_score(old, new)
    blend_dir = ensure_dir(output_dir / "blends")
    corr = float(old.corr(new, method="spearman"))
    for lam in lambdas:
        blend = ((1.0 - lam) * old + lam * new).rename("score")
        path = blend_dir / f"daily_blend_lambda_{lam:.2f}.pkl"
        blend.to_pickle(path)
        rows.append(
            {
                "lambda": lam,
                "path": str(path),
                "old_new_spearman_corr": corr,
                "rows": len(blend),
                "alignment": alignment,
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(blend_dir / "daily_blend_summary.csv", index=False)
    return summary


def parse_lambdas(text: str) -> list[float]:
    return [float(item.strip()) for item in str(text).split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--library", required=True)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--old-pred", default=None, help="Optional fixed OLD_PRED for compatibility blend.")
    parser.add_argument("--blend-lambdas", default="0.10,0.12")
    parser.add_argument("--data-start", default="2019-01-01")
    parser.add_argument("--data-end", default="2026-05-22")
    parser.add_argument("--train-start", default="2019-01-01")
    parser.add_argument("--update-start", default="2026-05-01")
    parser.add_argument("--update-end", default="2026-05-31")
    parser.add_argument("--train-window-days", type=int, default=0, help="0 means expanding window.")
    parser.add_argument("--half-life-days", type=float, default=180.0)
    parser.add_argument("--ridge-alpha", type=float, default=100.0)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--output-dir", default="outputs/daily_update_combiner")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.time()
    config = load_config(args.config)
    horizon = int(config["features"]["label_horizon"])
    output_dir = ensure_dir(resolve_path(args.output_dir))
    records = load_expressions(args.library, args.top_k)
    if not records:
        raise RuntimeError("No library expressions found.")

    print("==> Load panel")
    panel = load_panel(config["data"].get("root", "data"), start=args.data_start, end=args.data_end)
    panel = add_forward_label(panel, horizon=horizon)
    panel = panel.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    all_dates = pd.DatetimeIndex(pd.to_datetime(panel["trade_date"].unique())).sort_values()
    update_dates = trading_dates(panel, args.update_start, args.update_end)
    if len(update_dates) == 0:
        raise RuntimeError(f"No update dates between {args.update_start} and {args.update_end}.")

    print(f"==> Compute factor frame records={len(records)} n_jobs={args.n_jobs}")
    features, names = build_factor_frame(panel, records, max(1, int(args.n_jobs)))
    features = cs_zscore_columns(features, names)
    features[names] = features[names].fillna(0.0)
    features.to_pickle(output_dir / "daily_update_feature_frame.pkl")

    pred_parts = []
    metrics = []
    coef_rows = []
    for asof_date in update_dates:
        train_end = label_safe_train_end(all_dates, asof_date, horizon)
        if train_end is None:
            print(f"skip asof={asof_date.date()} no label-safe train end")
            continue
        train_start = train_window_start(args.train_start, train_end, args.train_window_days)
        train = features.loc[split_mask(features, str(train_start.date()), str(train_end.date()))].copy()
        today = features.loc[pd.to_datetime(features["trade_date"]) == asof_date].copy()
        if train.empty or today.empty:
            print(f"skip asof={asof_date.date()} train_rows={len(train)} today_rows={len(today)}")
            continue
        weights = recency_weights(train["trade_date"], train_end, args.half_life_days)
        coef, intercept = train_weighted_ridge(
            train[names].to_numpy(float),
            train["label"].to_numpy(float),
            weights,
            args.ridge_alpha,
        )
        today_scored = score_part(today, names, coef, intercept)
        pred_parts.append(today_scored[["trade_date", "ts_code", "score"]])

        train_scored = score_part(train, names, coef, intercept)
        train_ic = rank_ic_by_day(train_scored["score"], train_scored["label"], train_scored["trade_date"])
        metrics.append(
            {
                "asof_date": asof_date.date().isoformat(),
                "train_start": train_start.date().isoformat(),
                "train_end": train_end.date().isoformat(),
                "train_rows": int(len(train)),
                "pred_rows": int(len(today_scored)),
                "train_rank_ic": float(train_ic.mean()) if not train_ic.empty else np.nan,
                "train_rank_icir": float(train_ic.mean() / train_ic.std(ddof=1))
                if len(train_ic) > 1 and train_ic.std(ddof=1)
                else np.nan,
            }
        )
        coef_rows.append(pd.Series(coef, index=names, name=asof_date.date().isoformat()))
        print(
            f"asof={asof_date.date()} train={train_start.date()}..{train_end.date()} "
            f"rows={len(train)} pred_rows={len(today_scored)} train_ic={metrics[-1]['train_rank_ic']:.4f}"
        )

    if not pred_parts:
        raise RuntimeError("No daily predictions were generated.")
    pred_frame = pd.concat(pred_parts, ignore_index=True)
    new_pred = pred_series(pred_frame)
    new_pred_path = output_dir / "daily_new_pred.pkl"
    new_pred.to_pickle(new_pred_path)
    pd.DataFrame(metrics).to_csv(output_dir / "daily_update_metrics.csv", index=False)
    if coef_rows:
        pd.DataFrame(coef_rows).to_csv(output_dir / "daily_ridge_coefficients.csv")
    blend_summary = blend_with_old(args.old_pred, new_pred, parse_lambdas(args.blend_lambdas), output_dir)

    run_config = vars(args).copy()
    run_config["label_horizon"] = horizon
    run_config["generated_dates"] = [str(pd.Timestamp(d).date()) for d in update_dates]
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved daily new pred to {new_pred_path}")
    if not blend_summary.empty:
        print(blend_summary.to_string(index=False))
    print(f"Done in {(time.time() - started) / 60:.2f} min. Outputs under {output_dir}")


if __name__ == "__main__":
    main()
