from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.data_panel import load_panel, qlib_symbol
from src.factor_mining.genetic import evaluate_expr, parse_expr, simplify_expr
from src.factor_mining.ops import add_forward_label
from src.utils import ensure_dir


_WORKER_PANEL: pd.DataFrame | None = None


def load_expressions(path: str | Path, top_k: int | None = None) -> list[dict]:
    path = resolve_path(path)
    if path.suffix.lower() == ".json":
        records = json.loads(path.read_text(encoding="utf-8"))
    else:
        records = pd.read_csv(path).to_dict("records")
    out = []
    seen = set()
    for record in records:
        expr = record.get("deploy_expression") or record.get("expression")
        if not expr or expr in seen:
            continue
        seen.add(expr)
        out.append({**record, "deploy_expression": str(expr)})
        if top_k is not None and len(out) >= top_k:
            break
    return out


def split_mask(frame: pd.DataFrame, start: str, end: str) -> pd.Series:
    dates = pd.to_datetime(frame["trade_date"])
    return (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))


def _init_worker(panel: pd.DataFrame) -> None:
    global _WORKER_PANEL
    _WORKER_PANEL = panel


def _factor_worker(item: tuple[int, dict]) -> tuple[int, str, pd.Series | None, str | None]:
    if _WORKER_PANEL is None:
        raise RuntimeError("Worker panel is not initialized.")
    idx, record = item
    name = str(record.get("factor_id") or f"F_{idx:04d}")
    try:
        expr = simplify_expr(parse_expr(str(record["deploy_expression"])))
        values = evaluate_expr(expr, _WORKER_PANEL, {}).replace([np.inf, -np.inf], np.nan)
        return idx, name, values, None
    except Exception as exc:
        return idx, name, None, str(exc)


def build_factor_frame(panel: pd.DataFrame, records: list[dict], n_jobs: int) -> tuple[pd.DataFrame, list[str]]:
    data = panel[["trade_date", "ts_code", "label"]].copy()
    names = []
    tasks = list(enumerate(records))
    if n_jobs <= 1:
        _init_worker(panel)
        results = [_factor_worker(task) for task in tasks]
    else:
        ctx_name = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        ctx = mp.get_context(ctx_name)
        with ctx.Pool(processes=n_jobs, initializer=_init_worker, initargs=(panel,)) as pool:
            results = list(pool.imap_unordered(_factor_worker, tasks))
    for _, name, values, error in sorted(results, key=lambda item: item[0]):
        if error is not None:
            print(f"skip combiner factor={name} error={error}")
            continue
        if values is None:
            continue
        data[name] = values
        names.append(name)
    if not names:
        raise RuntimeError("No factors were computed for combiner.")
    return data, names


def cs_zscore_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = frame.copy()
    grouped = out.groupby("trade_date", sort=False)
    for col in columns:
        mean = grouped[col].transform("mean")
        std = grouped[col].transform("std").replace(0, np.nan)
        out[col] = ((out[col] - mean) / std).clip(-5, 5)
    return out


def train_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    mask = np.isfinite(y) & np.isfinite(x).all(axis=1)
    x = x[mask]
    y = y[mask]
    if len(x) == 0:
        raise RuntimeError("No finite rows for ridge training.")
    x_mean = x.mean(axis=0)
    x_std = x.std(axis=0)
    x_std[x_std == 0] = 1.0
    y_mean = float(y.mean())
    xs = (x - x_mean) / x_std
    xtx = xs.T @ xs
    reg = np.eye(xtx.shape[0]) * float(alpha)
    coef_scaled = np.linalg.solve(xtx + reg, xs.T @ (y - y_mean))
    coef = coef_scaled / x_std
    intercept = y_mean - float(x_mean @ coef)
    return coef, intercept


def rank_ic_by_day(pred: pd.Series, label: pd.Series, dates: pd.Series) -> pd.Series:
    tmp = pd.DataFrame({"pred": pred, "label": label, "trade_date": dates}).dropna()
    out = {}
    for date, group in tmp.groupby("trade_date", sort=False):
        if len(group) < 20 or group["pred"].nunique() <= 1 or group["label"].nunique() <= 1:
            continue
        out[date] = group["pred"].corr(group["label"], method="spearman")
    return pd.Series(out, dtype=float)


def pred_series(frame: pd.DataFrame, score_col: str = "score") -> pd.Series:
    idx = pd.MultiIndex.from_arrays(
        [pd.to_datetime(frame["trade_date"]), frame["ts_code"].map(qlib_symbol)],
        names=["datetime", "instrument"],
    )
    return pd.Series(frame[score_col].to_numpy(dtype=float), index=idx, name="score").sort_index()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--library", default="outputs/factors/factor_library/selected_expressions.json")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--data-start", default="2019-01-01")
    parser.add_argument("--data-end", default="2026-05-22")
    parser.add_argument("--train-start", default="2019-01-01")
    parser.add_argument("--train-end", default="2024-09-30")
    parser.add_argument("--valid-start", default="2024-10-01")
    parser.add_argument("--valid-end", default="2024-12-31")
    parser.add_argument("--pred-start", default="2025-01-01")
    parser.add_argument("--pred-end", default="2026-05-22")
    parser.add_argument("--ridge-alpha", type=float, default=100.0)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--output-dir", default="outputs/factors/factor_combiner")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    records = load_expressions(args.library, args.top_k)
    if not records:
        raise RuntimeError("No library expressions found.")
    panel = load_panel(config["data"].get("root", "data"), start=args.data_start, end=args.data_end)
    panel = add_forward_label(panel, horizon=int(config["features"]["label_horizon"]))
    panel = panel.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    features, names = build_factor_frame(panel, records, max(1, int(args.n_jobs)))
    features = cs_zscore_columns(features, names)
    features[names] = features[names].fillna(0.0)

    train = features.loc[split_mask(features, args.train_start, args.train_end)].copy()
    valid = features.loc[split_mask(features, args.valid_start, args.valid_end)].copy()
    pred_frame = features.loc[split_mask(features, args.pred_start, args.pred_end)].copy()
    coef, intercept = train_ridge(train[names].to_numpy(float), train["label"].to_numpy(float), args.ridge_alpha)
    for part in [train, valid, pred_frame]:
        part["score"] = part[names].to_numpy(float) @ coef + intercept

    output_dir = ensure_dir(resolve_path(args.output_dir))
    pd.Series(coef, index=names, name="coef").to_csv(output_dir / "ridge_coefficients.csv")
    metrics = []
    for split, part in [("train", train), ("valid", valid), ("pred_window", pred_frame)]:
        ic = rank_ic_by_day(part["score"], part["label"], part["trade_date"])
        metrics.append(
            {
                "split": split,
                "rank_ic": float(ic.mean()) if not ic.empty else np.nan,
                "rank_icir": float(ic.mean() / ic.std(ddof=1)) if len(ic) > 1 and ic.std(ddof=1) else np.nan,
                "hit_rate": float((ic > 0).mean()) if not ic.empty else np.nan,
                "rows": int(len(part)),
            }
        )
    pd.DataFrame(metrics).to_csv(output_dir / "combiner_metrics.csv", index=False)
    pred = pred_series(pred_frame)
    pred.to_pickle(output_dir / "new_pred.pkl")
    print(pd.DataFrame(metrics))
    print(f"Saved new pred to {output_dir / 'new_pred.pkl'}")


if __name__ == "__main__":
    main()
