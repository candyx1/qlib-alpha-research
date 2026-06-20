from __future__ import annotations

import argparse

import pandas as pd

from src.config import load_config, resolve_path
from src.data_panel import load_panel
from src.factor_mining.level2 import add_level2_factors
from src.factor_mining.level3 import mine_random_factors
from src.factor_mining.ops import add_forward_label, factor_summary
from src.utils import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--level", choices=["2", "3", "all"], default="all")
    return parser.parse_args()


def drop_correlated(summary: pd.DataFrame, frame: pd.DataFrame, top_k: int, max_abs_corr: float) -> pd.DataFrame:
    selected = []
    candidates = summary.dropna(subset=["icir"]).copy()
    for _, row in summary.iterrows():
        factor = row["factor"]
        if factor not in frame.columns:
            continue
        if not selected:
            selected.append(factor)
        else:
            sample = frame[selected + [factor]].dropna()
            if len(sample) > 200_000:
                sample = sample.sample(200_000, random_state=0)
            corr_values = sample.corr(method="spearman")[factor].drop(factor).abs()
            if corr_values.empty or corr_values.max() <= max_abs_corr:
                selected.append(factor)
        if len(selected) >= top_k:
            break
    if not selected:
        selected = candidates.head(top_k)["factor"].tolist()
    return summary.loc[summary["factor"].isin(selected)].copy()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    mining_cfg = config["factor_mining"]
    start = args.start or mining_cfg["start_date"]
    end = args.end or mining_cfg["end_date"]

    panel = load_panel(root=config["data"].get("root", "data"), start=start, end=end)
    panel = add_forward_label(panel, horizon=int(config["features"]["label_horizon"]))

    if args.level in {"2", "all"}:
        level2_frame, level2_factors = add_level2_factors(panel)
        summary = factor_summary(level2_frame, level2_factors)
        summary = drop_correlated(
            summary,
            level2_frame,
            int(mining_cfg["top_k"]),
            float(mining_cfg["max_abs_corr"]),
        )
        out = resolve_path(mining_cfg["level2_output"])
        ensure_dir(out.parent)
        summary.to_csv(out, index=False)
        print(f"Saved level-2 factor summary to {out}")

    if args.level in {"3", "all"}:
        base_frame, _ = add_level2_factors(panel)
        random_frame, meta = mine_random_factors(
            base_frame,
            candidates=int(mining_cfg["random_candidates"]),
            seed=int(mining_cfg["random_seed"]),
        )
        random_factors = [item["factor"] for item in meta]
        summary = factor_summary(random_frame, random_factors)
        meta_df = pd.DataFrame(meta)
        summary = summary.merge(meta_df, on="factor", how="left")
        summary = drop_correlated(
            summary,
            random_frame,
            int(mining_cfg["top_k"]),
            float(mining_cfg["max_abs_corr"]),
        )
        out = resolve_path(mining_cfg["level3_output"])
        ensure_dir(out.parent)
        summary.to_csv(out, index=False)
        print(f"Saved level-3 factor candidates to {out}")


if __name__ == "__main__":
    main()
