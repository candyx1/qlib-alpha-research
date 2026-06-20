from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import resolve_path
from src.factor_mining.formula_tokenizer import FormulaTokenizer
from src.utils import ensure_dir


def condition_from_row(row: pd.Series) -> str:
    category = str(row.get("category", "other"))
    complexity = int(row.get("complexity", 0) or 0)
    if complexity <= 4:
        complexity_bin = "low"
    elif complexity <= 8:
        complexity_bin = "medium"
    else:
        complexity_bin = "high"
    direction = int(row.get("direction", 1) or 1)
    return f"category={category};complexity={complexity_bin};direction={direction};"


def load_factor_table(path: str | Path) -> pd.DataFrame:
    path = resolve_path(path)
    frame = pd.read_csv(path)
    expr_col = "deploy_expression" if "deploy_expression" in frame.columns else "expression"
    frame = frame.loc[frame[expr_col].notna()].copy()
    frame["formula"] = frame[expr_col].astype(str)
    return frame.drop_duplicates("formula").reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/mature_factor_framework/evaluator/filtered_factors.csv")
    parser.add_argument("--top-k", type=int, default=5000)
    parser.add_argument("--min-reward", type=float, default=None)
    parser.add_argument("--output-dir", default="outputs/formula_generator/sft_data")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = load_factor_table(args.input)
    if "reward" in frame.columns:
        frame = frame.sort_values("reward", ascending=False)
    if args.min_reward is not None and "reward" in frame.columns:
        frame = frame.loc[frame["reward"] >= args.min_reward]
    frame = frame.head(args.top_k)
    records = []
    texts = []
    for _, row in frame.iterrows():
        prompt = condition_from_row(row)
        formula = str(row["formula"])
        records.append({"input": prompt, "output": formula, "reward": float(row.get("reward", np.nan))})
        texts.append(prompt + "\n" + formula)
    output_dir = ensure_dir(resolve_path(args.output_dir))
    data_path = output_dir / "sft.jsonl"
    with data_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    tokenizer = FormulaTokenizer.build(texts)
    tokenizer.save(output_dir / "tokenizer.json")
    print(f"Saved {len(records)} SFT rows to {data_path}")
    print(f"Saved tokenizer to {output_dir / 'tokenizer.json'}")


if __name__ == "__main__":
    main()
