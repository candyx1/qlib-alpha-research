from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.data_panel import load_panel
from src.factor_mining.genetic import evaluate_expr, parse_expr, simplify_expr
from src.factor_mining.ops import add_forward_label
from src.factor_mining.postprocess_genetic import split_frame
from src.utils import ensure_dir


_WORKER_PANEL: pd.DataFrame | None = None
_WORKER_VALID_INDEX: pd.Index | None = None


def load_table(path: str | Path) -> pd.DataFrame:
    path = resolve_path(path)
    frame = pd.read_csv(path)
    if "deploy_expression" not in frame.columns and "expression" not in frame.columns:
        raise ValueError(f"{path} must contain expression/deploy_expression.")
    frame["deploy_expression"] = frame.get("deploy_expression", frame["expression"]).fillna(frame["expression"]).astype(str)
    return frame.drop_duplicates("deploy_expression").reset_index(drop=True)


def factor_values(panel: pd.DataFrame, expression: str) -> pd.Series:
    expr = simplify_expr(parse_expr(expression))
    return evaluate_expr(expr, panel, {}).replace([np.inf, -np.inf], np.nan)


def _init_worker(panel: pd.DataFrame, valid_index: pd.Index) -> None:
    global _WORKER_PANEL, _WORKER_VALID_INDEX
    _WORKER_PANEL = panel
    _WORKER_VALID_INDEX = valid_index


def _value_worker(item: tuple[int, str]) -> tuple[int, pd.Series | None, str | None]:
    if _WORKER_PANEL is None or _WORKER_VALID_INDEX is None:
        raise RuntimeError("Worker is not initialized.")
    idx, expression = item
    try:
        values = factor_values(_WORKER_PANEL, expression).loc[_WORKER_VALID_INDEX]
        return idx, values, None
    except Exception as exc:
        return idx, None, str(exc)


def precompute_valid_values(
    table: pd.DataFrame,
    panel: pd.DataFrame,
    valid_index: pd.Index,
    n_jobs: int,
) -> tuple[dict[int, pd.Series], dict[int, str]]:
    tasks = [(int(idx), str(row["deploy_expression"])) for idx, row in table.iterrows()]
    values: dict[int, pd.Series] = {}
    errors: dict[int, str] = {}
    if n_jobs <= 1:
        _init_worker(panel, valid_index)
        results = [_value_worker(task) for task in tasks]
    else:
        ctx_name = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        ctx = mp.get_context(ctx_name)
        with ctx.Pool(processes=n_jobs, initializer=_init_worker, initargs=(panel, valid_index)) as pool:
            results = list(pool.imap_unordered(_value_worker, tasks))
    for idx, series, error in results:
        if error is not None:
            errors[idx] = error
        elif series is not None:
            values[idx] = series
    return values, errors


def select_library(
    table: pd.DataFrame,
    panel: pd.DataFrame,
    valid_start: str,
    valid_end: str,
    add_per_round: int,
    max_abs_corr: float,
    category_quota: int,
    n_jobs: int,
) -> pd.DataFrame:
    valid = split_frame(panel, valid_start, valid_end)
    value_map, errors = precompute_valid_values(table, panel, valid.index, n_jobs)
    selected = []
    selected_values = []
    category_counts: dict[str, int] = {}

    for _, row in table.sort_values("reward", ascending=False).iterrows():
        category = str(row.get("category", "other"))
        if category_quota > 0 and category_counts.get(category, 0) >= category_quota:
            continue
        expr = str(row["deploy_expression"])
        if int(row.name) in errors:
            print(f"skip library expr={expr} error={errors[int(row.name)]}")
            continue
        values = value_map.get(int(row.name))
        if values is None:
            continue
        values = values.replace([np.inf, -np.inf], np.nan)
        keep = True
        max_corr = 0.0
        for existing in selected_values:
            sample = pd.concat([values, existing], axis=1).dropna()
            if len(sample) < 100:
                continue
            corr = sample.iloc[:, 0].corr(sample.iloc[:, 1], method="spearman")
            if pd.notna(corr):
                max_corr = max(max_corr, abs(float(corr)))
                if abs(corr) > max_abs_corr:
                    keep = False
                    break
        if not keep:
            continue
        new_row = row.copy()
        new_row["factor_id"] = f"F_{len(selected):06d}"
        new_row["max_corr_selected"] = max_corr
        selected.append(new_row)
        selected_values.append(values)
        category_counts[category] = category_counts.get(category, 0) + 1
        if len(selected) >= add_per_round:
            break

    if not selected:
        return table.head(0)
    return pd.DataFrame(selected).reset_index(drop=True)


def write_selected_json(frame: pd.DataFrame, path: Path) -> None:
    cols = [
        "factor_id",
        "deploy_expression",
        "expression",
        "category",
        "direction",
        "reward",
        "complexity",
        "valid_rank_ic",
        "valid_rank_icir",
        "valid_topk_return_ann",
        "valid_topk_turnover",
        "valid_single_factor_max_drawdown",
        "max_corr_selected",
    ]
    records = frame[[col for col in cols if col in frame.columns]].to_dict("records")
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--evaluated", default="outputs/factors/mature_evaluator/filtered_factors.csv")
    parser.add_argument("--data-start", default="2019-01-01")
    parser.add_argument("--data-end", default="2026-05-22")
    parser.add_argument("--valid-start", default="2024-10-01")
    parser.add_argument("--valid-end", default="2024-12-31")
    parser.add_argument("--add-per-round", type=int, default=50)
    parser.add_argument("--max-abs-corr", type=float, default=0.70)
    parser.add_argument("--category-quota", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--output-dir", default="outputs/factors/factor_library")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    table = load_table(args.evaluated)
    panel = load_panel(config["data"].get("root", "data"), start=args.data_start, end=args.data_end)
    panel = add_forward_label(panel, horizon=int(config["features"]["label_horizon"]))
    panel = panel.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    selected = select_library(
        table,
        panel,
        valid_start=args.valid_start,
        valid_end=args.valid_end,
        add_per_round=args.add_per_round,
        max_abs_corr=args.max_abs_corr,
        category_quota=args.category_quota,
        n_jobs=args.n_jobs,
    )
    output_dir = ensure_dir(resolve_path(args.output_dir))
    selected.to_csv(output_dir / "factor_library.csv", index=False)
    write_selected_json(selected, output_dir / "selected_expressions.json")
    print(f"Saved factor library to {output_dir / 'factor_library.csv'}")
    print(f"Saved deploy expressions to {output_dir / 'selected_expressions.json'}")


if __name__ == "__main__":
    main()
