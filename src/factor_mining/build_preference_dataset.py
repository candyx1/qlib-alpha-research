from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd

from src.config import resolve_path
from src.factor_mining.build_sft_dataset import condition_from_row, load_factor_table
from src.utils import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/mature_factor_framework/evaluator/evaluated_factors.csv")
    parser.add_argument("--pairs-per-category", type=int, default=2000)
    parser.add_argument("--min-reward-gap", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs/formula_generator/pref_data")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    frame = load_factor_table(args.input)
    if "reward" not in frame.columns:
        raise ValueError("--input must contain a reward column.")
    frame = frame.dropna(subset=["reward"]).sort_values("reward", ascending=False)
    rows = []
    for category, group in frame.groupby(frame.get("category", pd.Series("other", index=frame.index))):
        group = group.reset_index(drop=True)
        if len(group) < 2:
            continue
        top = group.head(max(1, len(group) // 3))
        bottom = group.tail(max(1, len(group) // 3))
        attempts = 0
        target = min(args.pairs_per_category, len(top) * len(bottom))
        while len([r for r in rows if r["category"] == category]) < target and attempts < target * 20:
            attempts += 1
            chosen = top.iloc[rng.randrange(len(top))]
            rejected = bottom.iloc[rng.randrange(len(bottom))]
            gap = float(chosen["reward"] - rejected["reward"])
            if gap < args.min_reward_gap:
                continue
            rows.append(
                {
                    "condition": condition_from_row(chosen),
                    "category": str(category),
                    "chosen": str(chosen["formula"]),
                    "rejected": str(rejected["formula"]),
                    "reward_chosen": float(chosen["reward"]),
                    "reward_rejected": float(rejected["reward"]),
                    "reward_gap": gap,
                }
            )
    output_dir = ensure_dir(resolve_path(args.output_dir))
    path = output_dir / "preference.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} preference pairs to {path}")


if __name__ == "__main__":
    main()
