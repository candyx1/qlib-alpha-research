from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import resolve_path
from src.data_panel import qlib_symbol
from src.qlib_adapter.blend_pred import cs_rank_zscore, load_score
from src.utils import ensure_dir


def load_features(path: str | Path) -> pd.DataFrame:
    path = resolve_path(path)
    frame = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    frame = frame.copy()
    frame["datetime"] = pd.to_datetime(frame["trade_date"])
    frame["instrument"] = frame["ts_code"].map(qlib_symbol)
    return frame


def rank_ic_by_day(frame: pd.DataFrame, score_col: str, label_col: str = "label") -> pd.Series:
    rows = {}
    for date, group in frame.dropna(subset=[score_col, label_col]).groupby("datetime", sort=False):
        if len(group) < 20 or group[score_col].nunique() <= 1 or group[label_col].nunique() <= 1:
            continue
        rows[date] = group[score_col].corr(group[label_col], method="spearman")
    return pd.Series(rows, dtype=float)


def attach_base_rank(features: pd.DataFrame, base_pred: str | None, top_ns: list[int]) -> pd.DataFrame:
    if not base_pred:
        return features
    base = cs_rank_zscore(load_score(base_pred)).rename("base_score").reset_index()
    base.columns = ["datetime", "instrument", "base_score"]
    merged = features.merge(base, on=["datetime", "instrument"], how="left")
    merged["base_rank"] = merged.groupby("datetime", sort=False)["base_score"].rank(ascending=False, method="first")
    for n in top_ns:
        merged[f"base_top{n}"] = (merged["base_rank"] <= n).astype(float)
    return merged


def parse_ints(text: str) -> list[int]:
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True)
    parser.add_argument("--base-pred", default=None)
    parser.add_argument("--top-ns", default="50,100,200")
    parser.add_argument("--output-dir", default="outputs/news_alpha/diagnostics")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    top_ns = parse_ints(args.top_ns)
    frame = attach_base_rank(load_features(args.features), args.base_pred, top_ns)
    output_dir = ensure_dir(resolve_path(args.output_dir))

    groups = {
        "all": pd.Series(True, index=frame.index),
        "has_news": frame.get("has_news", 0) > 0,
        "no_news": frame.get("has_news", 0) <= 0,
        "neg_news_1d": frame.get("neg_news_count_1d", 0) > 0,
        "neg_news_3d": frame.get("neg_news_count_3d", 0) > 0,
        "positive_event_3d": frame.get("event_positive_score_3d", 0) > 0,
        "negative_event_3d": frame.get("event_negative_score_3d", 0) > 0,
    }
    for n in top_ns:
        col = f"base_top{n}"
        if col in frame:
            groups[col] = frame[col] > 0
            groups[f"{col}_has_news"] = (frame[col] > 0) & (frame.get("has_news", 0) > 0)
            groups[f"{col}_neg_news_3d"] = (frame[col] > 0) & (frame.get("neg_news_count_3d", 0) > 0)

    rows = []
    for name, mask in groups.items():
        part = frame.loc[mask].copy()
        if part.empty:
            continue
        rows.append(
            {
                "group": name,
                "rows": int(len(part)),
                "stock_day_coverage": float(len(part) / max(len(frame), 1)),
                "mean_label": float(part["label"].mean()),
                "median_label": float(part["label"].median()),
                "bottom20_rate": float((part["label"].rank(pct=True) <= 0.20).mean()) if part["label"].notna().any() else np.nan,
                "avg_news_count_1d": float(part.get("news_count_1d", pd.Series(0, index=part.index)).mean()),
                "avg_neg_news_count_3d": float(part.get("neg_news_count_3d", pd.Series(0, index=part.index)).mean()),
            }
        )
    pd.DataFrame(rows).to_csv(output_dir / "coverage_groups.csv", index=False)

    score_cols = [
        col
        for col in [
            "sent_decay_3d",
            "sent_decay_5d",
            "neg_news_count_3d",
            "neg_sent_min_3d",
            "event_positive_score_3d",
            "event_negative_score_3d",
            "news_count_z20",
        ]
        if col in frame.columns
    ]
    ic_rows = []
    candidate_masks = {"all": pd.Series(True, index=frame.index)}
    for n in top_ns:
        col = f"base_top{n}"
        if col in frame:
            candidate_masks[col] = frame[col] > 0
    for scope, mask in candidate_masks.items():
        part = frame.loc[mask]
        for col in score_cols:
            ic = rank_ic_by_day(part, col)
            ic_rows.append(
                {
                    "scope": scope,
                    "feature": col,
                    "rank_ic": float(ic.mean()) if not ic.empty else np.nan,
                    "rank_icir": float(ic.mean() / ic.std(ddof=1)) if len(ic) > 1 and ic.std(ddof=1) else np.nan,
                    "days": int(len(ic)),
                }
            )
    pd.DataFrame(ic_rows).to_csv(output_dir / "feature_ic_by_scope.csv", index=False)
    print(f"Saved news diagnostics to {output_dir}")


if __name__ == "__main__":
    main()
