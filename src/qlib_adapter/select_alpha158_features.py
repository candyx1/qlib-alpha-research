from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

import qlib
from qlib.contrib.data.loader import Alpha158DL
from qlib.data import D

from src.config import resolve_path
from src.utils import ensure_dir


_WORKER_FRAME: pd.DataFrame | None = None
_WORKER_TRAIN_INDEX: pd.Index | None = None
_WORKER_VALID_INDEX: pd.Index | None = None


def date_level(frame: pd.DataFrame) -> int | str:
    for name in ["datetime", "date", "trade_date"]:
        if name in frame.index.names:
            return name
    return 0


def rank_ic(frame: pd.DataFrame, feature: str, label: str = "LABEL0") -> pd.Series:
    values = {}
    for date, group in frame[[feature, label]].dropna().groupby(level=date_level(frame), sort=False):
        if len(group) < 20 or group[feature].nunique() <= 1 or group[label].nunique() <= 1:
            continue
        values[date] = group[feature].corr(group[label], method="spearman")
    return pd.Series(values, name=feature).dropna()


def summarize(frame: pd.DataFrame, feature: str) -> dict[str, float]:
    ic = rank_ic(frame, feature)
    coverage = float(frame[feature].notna().mean())
    if ic.empty:
        return {"coverage": coverage, "rank_ic": np.nan, "rank_icir": np.nan}
    std = ic.std(ddof=1)
    return {
        "coverage": coverage,
        "rank_ic": float(ic.mean()),
        "rank_icir": float(ic.mean() / std) if std and np.isfinite(std) else np.nan,
    }


def score_row(row: dict[str, float], complexity_penalty: float = 0.0) -> float:
    ic = row["valid_rank_ic"]
    icir = row["valid_rank_icir"]
    coverage = row["valid_coverage"]
    if not np.isfinite(ic) or not np.isfinite(icir) or not np.isfinite(coverage):
        return -1e9
    return abs(icir) * math.sqrt(max(coverage, 1e-6)) + abs(ic) * 5.0 - complexity_penalty


def signs_match(left: float, right: float) -> bool:
    if not np.isfinite(left) or not np.isfinite(right):
        return False
    return left == 0 or right == 0 or np.sign(left) == np.sign(right)


def _init_worker(frame: pd.DataFrame, train_index: pd.Index, valid_index: pd.Index) -> None:
    global _WORKER_FRAME, _WORKER_TRAIN_INDEX, _WORKER_VALID_INDEX
    _WORKER_FRAME = frame
    _WORKER_TRAIN_INDEX = train_index
    _WORKER_VALID_INDEX = valid_index


def _score_worker(feature: str) -> dict[str, float | str]:
    if _WORKER_FRAME is None or _WORKER_TRAIN_INDEX is None or _WORKER_VALID_INDEX is None:
        raise RuntimeError("Worker frame is not initialized.")
    return score_feature(feature, _WORKER_FRAME, _WORKER_TRAIN_INDEX, _WORKER_VALID_INDEX)


def score_feature(feature: str, frame: pd.DataFrame, train_index: pd.Index, valid_index: pd.Index) -> dict[str, float | str]:
    row: dict[str, float | str] = {"feature": feature}
    try:
        train_summary = summarize(frame.loc[train_index], feature)
        valid_summary = summarize(frame.loc[valid_index], feature)
    except Exception as exc:
        return {
            **row,
            "error": str(exc),
            "train_coverage": np.nan,
            "train_rank_ic": np.nan,
            "train_rank_icir": np.nan,
            "valid_coverage": np.nan,
            "valid_rank_ic": np.nan,
            "valid_rank_icir": np.nan,
            "select_score": -1e9,
        }
    for key, value in train_summary.items():
        row[f"train_{key}"] = value
    for key, value in valid_summary.items():
        row[f"valid_{key}"] = value
    row["select_score"] = score_row(row)
    return row


def score_features(frame: pd.DataFrame, features: list[str], train_index: pd.Index, valid_index: pd.Index, n_jobs: int) -> pd.DataFrame:
    if n_jobs <= 1:
        rows = [score_feature(feature, frame, train_index, valid_index) for feature in features]
    else:
        ctx_name = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        ctx = mp.get_context(ctx_name)
        with ctx.Pool(processes=n_jobs, initializer=_init_worker, initargs=(frame, train_index, valid_index)) as pool:
            rows = pool.map(_score_worker, features)
    return pd.DataFrame(rows).sort_values("select_score", ascending=False)


def split_index(frame: pd.DataFrame, start: str, end: str) -> pd.Index:
    dates = pd.to_datetime(frame.index.get_level_values(date_level(frame)))
    return frame.index[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider-uri", default="qlib_data/aifinal_cn")
    parser.add_argument("--market", default="a_stock")
    parser.add_argument("--region", default="cn")
    parser.add_argument("--data-start", default="2019-01-01")
    parser.add_argument("--data-end", default="2024-12-31")
    parser.add_argument("--train-start", default="2019-01-01")
    parser.add_argument("--train-end", default="2024-09-30")
    parser.add_argument("--valid-start", default="2024-10-01")
    parser.add_argument("--valid-end", default="2024-12-31")
    parser.add_argument("--label", default="Ref($close, -2) / Ref($close, -1) - 1")
    parser.add_argument("--top-k", type=int, default=60)
    parser.add_argument("--min-coverage", type=float, default=0.6)
    parser.add_argument("--require-sign-consistency", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--output-dir", default="outputs/factors/alpha158_selection")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    qlib.init(provider_uri=str(resolve_path(args.provider_uri)), region=args.region)
    fields, names = Alpha158DL.get_feature_config()
    instruments = D.instruments(args.market)
    frame = D.features(
        instruments,
        [*fields, args.label],
        start_time=args.data_start,
        end_time=args.data_end,
        freq="day",
    )
    frame.columns = [*names, "LABEL0"]
    frame = frame.replace([np.inf, -np.inf], np.nan).sort_index()

    train_index = split_index(frame, args.train_start, args.train_end)
    valid_index = split_index(frame, args.valid_start, args.valid_end)
    table = score_features(frame, list(names), train_index, valid_index, args.n_jobs)
    mask = table["valid_coverage"] >= args.min_coverage
    mask &= np.isfinite(table["select_score"])
    if args.require_sign_consistency:
        mask &= table.apply(lambda row: signs_match(row["train_rank_ic"], row["valid_rank_ic"]), axis=1)
    selected = table.loc[mask].head(args.top_k).copy()

    output_dir = ensure_dir(resolve_path(args.output_dir))
    table.to_csv(output_dir / "alpha158_feature_scores.csv", index=False)
    selected.to_csv(output_dir / "selected_alpha158_features.csv", index=False)
    features = selected["feature"].tolist()
    (output_dir / "selected_alpha158_features.json").write_text(json.dumps(features, indent=2), encoding="utf-8")
    print(f"Saved Alpha158 feature scores to {output_dir / 'alpha158_feature_scores.csv'}")
    print(f"Saved top {len(features)} Alpha158 features to {output_dir / 'selected_alpha158_features.json'}")


if __name__ == "__main__":
    main()
