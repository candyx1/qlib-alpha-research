from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import resolve_path
from src.utils import ensure_dir


def load_score(path: str | Path) -> pd.Series:
    obj = pd.read_pickle(resolve_path(path))
    if isinstance(obj, pd.DataFrame):
        if "score" in obj.columns:
            obj = obj["score"]
        else:
            obj = obj.iloc[:, 0]
    obj = obj.astype(float)
    obj.name = "score"
    return obj.sort_index()


def cs_rank_zscore(score: pd.Series) -> pd.Series:
    frame = score.rename("score").reset_index()
    date_col = frame.columns[0]
    grouped = frame.groupby(date_col, sort=False)["score"]
    rank = grouped.rank(pct=True)
    mean = rank.groupby(frame[date_col]).transform("mean")
    std = rank.groupby(frame[date_col]).transform("std").replace(0, pd.NA)
    frame["score"] = ((rank - mean) / std).fillna(0.0)
    return pd.Series(frame["score"].to_numpy(float), index=score.index, name="score")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-pred", required=True)
    parser.add_argument("--new-pred", required=True)
    parser.add_argument("--lambdas", default="0.05,0.10,0.20,0.30,0.50")
    parser.add_argument("--output-dir", default="outputs/pred_blends")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    old = cs_rank_zscore(load_score(args.old_pred))
    new = cs_rank_zscore(load_score(args.new_pred))
    index = old.index.intersection(new.index)
    if len(index) == 0:
        raise RuntimeError("old_pred and new_pred have no overlapping index.")
    old = old.loc[index]
    new = new.loc[index]
    output_dir = ensure_dir(resolve_path(args.output_dir))
    rows = []
    for text in args.lambdas.split(","):
        lam = float(text.strip())
        blend = ((1.0 - lam) * old + lam * new).rename("score")
        path = output_dir / f"blend_lambda_{lam:.2f}.pkl"
        blend.to_pickle(path)
        corr = float(old.corr(new, method="spearman"))
        rows.append({"lambda": lam, "path": str(path), "old_new_spearman_corr": corr, "rows": len(blend)})
    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "blend_summary.csv", index=False)
    print(summary)
    print(f"Saved blended preds to {output_dir}")


if __name__ == "__main__":
    main()
