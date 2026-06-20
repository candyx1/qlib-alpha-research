from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.qlib_adapter.blend_pred import cs_rank_zscore, load_score
from src.utils import ensure_dir
from src.config import resolve_path


def parse_weights(text: str) -> list[tuple[str, float, str]]:
    specs = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 3:
            raise ValueError("--weights entries must be name:weight:path")
        name, weight, path = parts
        specs.append((name, float(weight), path))
    if not specs:
        raise ValueError("No weights provided.")
    return specs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, help="Comma-separated name:weight:path entries.")
    parser.add_argument("--output", default="outputs/pred_blends/blend_multi.pkl")
    parser.add_argument("--summary", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    specs = parse_weights(args.weights)
    scores = {}
    for name, _, path in specs:
        scores[name] = cs_rank_zscore(load_score(path))
    index = None
    for score in scores.values():
        index = score.index if index is None else index.intersection(score.index)
    if index is None or len(index) == 0:
        raise RuntimeError("Input predictions have no overlapping index.")
    total_weight = sum(weight for _, weight, _ in specs)
    if abs(total_weight) < 1e-12:
        raise ValueError("Total weight must be non-zero.")
    blend = None
    rows = []
    for name, weight, _ in specs:
        series = scores[name].loc[index]
        scaled_weight = weight / total_weight
        blend = scaled_weight * series if blend is None else blend + scaled_weight * series
        rows.append({"name": name, "raw_weight": weight, "normalized_weight": scaled_weight, "rows": len(series)})
    blend = blend.rename("score").sort_index()
    output = resolve_path(args.output)
    ensure_dir(output.parent)
    blend.to_pickle(output)
    summary_path = resolve_path(args.summary) if args.summary else output.with_suffix(".summary.csv")
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    print(pd.DataFrame(rows))
    print(f"Saved multi-pred blend to {output}")


if __name__ == "__main__":
    main()
